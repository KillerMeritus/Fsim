#!/usr/bin/env python
"""
GRPO Training v2 — FarmSimulation
===================================
Key improvements over v1:
  - Model: Qwen2.5-1.5B (better instruction following)
  - Task 2 (market timing pressure eliminates passive-play)
  - Context-engineered system prompt with explicit DO/DON'T rules
  - Hardened reward: anti_wait (-0.5), strategic action bonus
  - Heuristic agent completes episodes (fast reward signal)
  - Group size K=8 for better advantage estimates
  - Rank-based advantage normalization
"""

import json
import os
import re
import sys
import textwrap
from typing import Any, Dict, List

import requests

# ── Config ────────────────────────────────────────────────────────────────────

SPACE_URL = os.getenv("FARMING_ENV_URL", "http://127.0.0.1:7860")
HF_USERNAME = os.getenv("HF_USERNAME", "your_hf_username")
REPO_ID = f"{HF_USERNAME}/qwen-1.5b-farmsim-grpo-v2"
MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
TASK_ID = 2   # Task 2: market timing pressure, overhead costs, 45 days
NUM_SEEDS = 200
MAX_STEPS = os.getenv("MAX_STEPS", 200)

# ── Context-Engineered System Prompt ─────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""\
    You are an expert autonomous farm manager. Your goal: maximize net worth before the episode ends.

    DECISION PRIORITY — check in order, take the FIRST applicable action:
    1. If any plot is MATURE → harvest it NOW (crops wither in only 3 days!)
    2. If you have seeds AND an empty plot → plant immediately
    3. If any crop's soil_moisture < 0.50 AND you have water → irrigate that plot
    4. If water_tank < 0.35 AND aquifer > 0 → pump_water (costs $5)
    5. If money > $20 AND seeds = 0 → buy_seeds (wheat=fast, corn=most profit)
    6. If storage has crops AND sell_price > 7d_avg → sell now
    7. If a plot has weeds → pull_weeds (weeds steal nutrients)
    8. If a plot has pests → spray_pesticide (pests grow exponentially!)
    9. Labor hours exhausted → end_day
    10. Nothing else to do → end_day (NEVER choose wait)

    CROPS CHEATSHEET:
      wheat: 7 days, $8/kg sell, low water — best for Task 1 & early game
      rice:  12 days, $14/kg sell, high water — good mid-game
      corn:  18 days, $20/kg sell, moderate water — best profit per plot

    CRITICAL RULES:
    - NEVER choose "wait" — it burns your entire day's labor budget with zero benefit
    - Harvest IMMEDIATELY when mature — withered crops = total loss
    - Sell ABOVE the 7-day average price shown in the market section
    - Keep soil moisture above 30% at all times

    Reply with EXACTLY one JSON object (omit unused fields):
    {"action_type": "...", "plot_id": 0, "seed_type": "wheat", "quantity": 4}

    Valid action_type: buy_seeds, plant, irrigate, harvest, sell, pump_water,
    apply_fertilizer, spray_pesticide, pull_weeds, buy_plot, clear, end_day""")


# ── Farm Env Client ───────────────────────────────────────────────────────────

class FarmEnvClient:
    def __init__(self, base_url: str = SPACE_URL):
        self.base_url = base_url.rstrip("/")
        self._s = requests.Session()

    def health(self) -> bool:
        try:
            return self._s.get(f"{self.base_url}/health", timeout=5).status_code == 200
        except Exception:
            return False

    @staticmethod
    def _unwrap(raw: Dict[str, Any]) -> Dict[str, Any]:
        if "observation" in raw:
            flat = dict(raw["observation"])
            flat["reward"] = raw.get("reward", 0.0)
            flat["done"] = raw.get("done", False)
            flat["metadata"] = raw.get("metadata", {})
            return flat
        return raw

    def reset(self, task_id: int = TASK_ID, noise_seed: int = 42) -> Dict[str, Any]:
        r = self._s.post(f"{self.base_url}/reset",
                         json={"task_id": task_id, "noise_seed": noise_seed}, timeout=30)
        r.raise_for_status()
        return self._unwrap(r.json())

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        r = self._s.post(f"{self.base_url}/step", json={"action": action}, timeout=30)
        r.raise_for_status()
        return self._unwrap(r.json())


# ── Action Parser ─────────────────────────────────────────────────────────────

_VALID = {
    "wait", "buy_seeds", "plant", "irrigate", "harvest", "sell",
    "pump_water", "apply_fertilizer", "spray_pesticide", "pull_weeds",
    "buy_plot", "clear", "end_day",
}
_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_action(text: str) -> Dict[str, Any]:
    if not text or not text.strip():
        return {"action_type": "end_day"}
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict):
            return obj.get("action", obj) if "action" in obj else obj
    except json.JSONDecodeError:
        pass
    for m in _JSON_RE.finditer(text):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj.get("action", obj) if "action" in obj else obj
        except json.JSONDecodeError:
            continue
    return {"action_type": "end_day"}


def validate_action(a: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(a, dict) or a.get("action_type") not in _VALID:
        return {"action_type": "end_day"}
    out = {"action_type": a["action_type"]}
    for field, cast in [("plot_id", int), ("quantity", int)]:
        if field in a:
            try:
                out[field] = cast(a[field])
            except (ValueError, TypeError):
                pass
    if "seed_type" in a and a["seed_type"] in {"wheat", "rice", "corn"}:
        out["seed_type"] = a["seed_type"]
    return out


# ── Heuristic Agent (for fast episode completion after first LLM action) ──────

def heuristic_action(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Rule-based agent used to COMPLETE episodes quickly after the LLM's first move.
    This lets us evaluate the quality of the first action without running LLM inference
    for all subsequent steps (which would be 100× slower)."""
    plots = obs.get("plots", [])
    water = obs.get("water_tank", 0.5)     # fraction 0-1
    aquifer = obs.get("aquifer", 0)
    storage = obs.get("storage", {})
    seeds = obs.get("seed_inventory", {})
    money = obs.get("money", 0)
    prices = obs.get("market_prices", {})
    labor = obs.get("labor_remaining", 10)

    # 1. Harvest mature
    for p in plots:
        if p.get("stage") == "mature":
            return {"action_type": "harvest", "plot_id": p["plot_id"]}

    # 2. Pump water if very low
    if water < 0.25 and aquifer > 0 and money >= 5:
        return {"action_type": "pump_water"}

    # 3. Irrigate critical crops
    for p in plots:
        if p.get("stage") not in ("empty", "withered") and p.get("soil_moisture", 1) < 0.35:
            if water > 0.15:
                return {"action_type": "irrigate", "plot_id": p["plot_id"]}

    # 4. Pull weeds
    for p in plots:
        if p.get("has_weeds") and p.get("stage") not in ("empty", "withered"):
            return {"action_type": "pull_weeds", "plot_id": p["plot_id"]}

    # 5. Spray pests
    for p in plots:
        if p.get("has_pests") and p.get("stage") not in ("empty", "withered") and money >= 1.5:
            return {"action_type": "spray_pesticide", "plot_id": p["plot_id"]}

    # 6. Plant empty plots
    wheat = seeds.get("wheat", 0)
    for p in plots:
        if p.get("stage") == "empty":
            if wheat > 0:
                return {"action_type": "plant", "plot_id": p["plot_id"], "seed_type": "wheat"}
            elif money >= 5:
                return {"action_type": "buy_seeds", "seed_type": "wheat", "quantity": 4}

    # 7. Sell storage
    for crop, qty in storage.items():
        if qty > 0:
            p_info = prices.get(crop, {})
            avg_7d = p_info.get("avg_7d", 0) if isinstance(p_info, dict) else 0
            sell_price = p_info.get("sell_price", 0) if isinstance(p_info, dict) else 0
            if sell_price >= avg_7d * 0.95:  # sell at/above avg
                return {"action_type": "sell", "seed_type": crop, "quantity": max(1, int(qty))}

    return {"action_type": "end_day"}


# ── Reward Functions ──────────────────────────────────────────────────────────

_ROLLOUT_CACHE: Dict[tuple, float] = {}


def get_rollout_grade(first_action_text: str, task_id: int, noise_seed: int) -> float:
    """
    Evaluates the LLM's first action by:
    1. Executing that action in the env
    2. Completing the rest of the episode with the fast heuristic agent
    3. Returning the final episode grade (0.01 - 0.99)

    Using heuristic completion makes this ~100x faster than LLM completion.
    """
    cache_key = (first_action_text, task_id, noise_seed)
    if cache_key in _ROLLOUT_CACHE:
        return _ROLLOUT_CACHE[cache_key]

    action = validate_action(parse_action(first_action_text))
    env = FarmEnvClient()

    try:
        obs = env.reset(task_id=task_id, noise_seed=noise_seed)
        obs = env.step(action)

        steps = 1
        while not obs.get("done", False) and steps < int(MAX_STEPS):
            obs = env.step(heuristic_action(obs))
            steps += 1

        grade = float(obs.get("metadata", {}).get("grade", 0.01))
    except Exception as e:
        print(f"  [rollout error] {e}")
        grade = 0.01

    _ROLLOUT_CACHE[cache_key] = grade
    return grade


def reward_grade(prompts, completions, **kwargs) -> List[float]:
    """Main signal: episode grade × 2 (scaled to ~0-2 range)."""
    task_ids = kwargs.get("task_id", [TASK_ID] * len(completions))
    seeds = kwargs.get("noise_seed", list(range(len(completions))))
    rewards = []
    for completion, t_id, seed in zip(completions, task_ids, seeds):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        grade = get_rollout_grade(text, int(t_id), int(seed))
        rewards.append(grade * 2.0)
    return rewards


def reward_anti_wait(prompts, completions, **kwargs) -> List[float]:
    """Hard penalty for choosing wait — the primary exploit we're fixing."""
    rewards = []
    for completion in completions:
        text = completion[0]["content"] if isinstance(completion, list) else completion
        action = parse_action(text)
        if action.get("action_type") == "wait":
            rewards.append(-0.5)
        elif action.get("action_type") in ("end_day", "harvest", "plant", "sell"):
            rewards.append(0.2)   # bonus for high-value actions
        else:
            rewards.append(0.05)
    return rewards


def reward_format(prompts, completions, **kwargs) -> List[float]:
    """Reward valid JSON with a non-wait action type."""
    rewards = []
    for completion in completions:
        text = completion[0]["content"] if isinstance(completion, list) else completion
        action = parse_action(text)
        act = action.get("action_type", "")
        if act in _VALID and act != "wait":
            rewards.append(0.3)
        elif act == "wait":
            rewards.append(-0.2)
        else:
            rewards.append(-0.3)
    return rewards


def reward_strategic(prompts, completions, **kwargs) -> List[float]:
    """Reward strategic actions proportionally to their farming value."""
    tier = {
        "harvest": 0.5, "sell": 0.4,
        "plant": 0.35, "buy_seeds": 0.3,
        "irrigate": 0.25, "apply_fertilizer": 0.2, "pump_water": 0.2,
        "pull_weeds": 0.15, "spray_pesticide": 0.15, "clear": 0.1,
        "end_day": 0.05, "buy_plot": 0.05,
        "wait": -0.5,
    }
    rewards = []
    for completion in completions:
        text = completion[0]["content"] if isinstance(completion, list) else completion
        action = parse_action(text)
        rewards.append(tier.get(action.get("action_type", "wait"), 0.0))
    return rewards


# ── Prompt Builder ────────────────────────────────────────────────────────────

def build_user_message(obs: Dict[str, Any], history: List[str]) -> str:
    # Use narrative_text if available (richer LLM signal), fall back to text_summary
    state = obs.get("narrative_text") or obs.get("text_summary", "(no state)")
    valid = obs.get("valid_actions", [])
    hist = "\n".join(history[-3:]) if history else "(none)"
    return textwrap.dedent(f"""\
        FARM STATE:
        {state}

        VALID ACTIONS THIS STEP: {', '.join(valid) if valid else '(any)'}

        RECENT HISTORY (last 3 actions):
        {hist}

        Reply with ONE JSON action. Remember: NEVER choose wait.""")


# ── Dataset Builder ───────────────────────────────────────────────────────────

def build_dataset(tokenizer, num_seeds: int = NUM_SEEDS):
    """Sample initial observations from Task 2 to build the prompt dataset."""
    from datasets import Dataset
    env = FarmEnvClient()
    if not env.health():
        raise RuntimeError(f"Farming env not reachable at {SPACE_URL}. Start it first.")

    rows = []
    for seed in range(num_seeds):
        try:
            obs = env.reset(task_id=TASK_ID, noise_seed=seed)
            msg = build_user_message(obs, [])
            chat = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user",   "content": msg}],
                tokenize=False, add_generation_prompt=True,
            )
            rows.append({"prompt": chat, "task_id": TASK_ID, "noise_seed": seed})
        except Exception as e:
            print(f"  [seed {seed}] {e}")

    print(f"Built dataset: {len(rows)} prompts from Task {TASK_ID}")
    return Dataset.from_list(rows)


# ── Main Training ─────────────────────────────────────────────────────────────

def train():
    from unsloth import FastLanguageModel
    from trl import GRPOConfig, GRPOTrainer

    print("Loading model:", MODEL_NAME)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=1280,
        load_in_4bit=True,
        fast_inference=True,
        enforce_eager=True,        # fixes vLLM torch.compile RuntimeError on T4/L4
        max_lora_rank=16,
        gpu_memory_utilization=0.75,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    dataset = build_dataset(tokenizer)

    args = GRPOConfig(
        # Model
        max_prompt_length=1200,
        max_completion_length=100,
        # GRPO
        num_generations=8,          # K=8 group size for better advantage estimates
        temperature=1.0,
        beta=0.0,                   # No KL penalty (faster, Task 2 provides enough signal)
        epsilon=0.2,
        epsilon_high=0.28,
        loss_type="dapo",           # DAPO handles reward variance better than vanilla GRPO
        mask_truncated_completions=True,
        # Optimizer
        learning_rate=3e-6,
        optim="adamw_8bit",
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        max_grad_norm=0.1,
        # Batch
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,   # effective batch = 8
        max_steps=60,
        # Logging
        logging_steps=1,
        save_steps=15,
        output_dir="grpo_farm_v2_1.5b",
        report_to="wandb",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            reward_grade,       # Main signal: episode outcome
            reward_anti_wait,   # Hard deterrent: punish wait
            reward_format,      # JSON compliance
            reward_strategic,   # Action quality tier
        ],
        args=args,
        train_dataset=dataset,
    )

    print("Starting training...")
    trainer.train()

    # Save & push
    output_dir = "grpo_farm_v2_1.5b_final"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved to {output_dir}")

    try:
        model.push_to_hub(REPO_ID)
        tokenizer.push_to_hub(REPO_ID)
        print(f"Pushed to https://huggingface.co/{REPO_ID}")
    except Exception as e:
        print(f"Push failed (push manually): {e}")

    return trainer


if __name__ == "__main__":
    train()
