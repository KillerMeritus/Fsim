# FarmSimulation — Codebase Deep-Dive & Living Context

> **Written by:** Antigravity (AI pair programmer)  
> **Date:** 2026-04-26  
> **Purpose:** Single source of truth for understanding this project before touching any code. Read this alongside `CLAUDE.md` and `IMPLEMENTATION_PLAN.md`.

---

## 1. What Is This Project?

**FarmSimulation** (`farming-env`) is a *reinforcement learning environment* built for the **Meta PyTorch OpenEnv Hackathon**. It is:

- An `openenv`-compatible server (REST API: `/reset`, `/step`, `/state`, `/health`)
- A **farm management game** where an AI agent must survive 30–60 days by growing and selling crops
- Backed by a **physics engine** grounded in real agricultural science (FAO-56 hydrology, Almgren-Chriss market impact, pest ecology)
- Evaluated with a **multi-dimensional rubric** (profit, stewardship, efficiency, timing)

The key differentiator: this environment is **LLM-native** — the observation includes a rich natural-language narrative (noisy farmer's journal, market gossip, weather radio) that forces the agent to reason in prose, not just parse JSON arrays.

---

## 2. Repository Map

```
Fsim/
├── models.py                  # ALL Pydantic schemas + ALL constants (THE canonical source)
├── train.py                   # GRPO training script (LoRA, 4-bit, value-net-free)
├── inference.py               # Baseline LLM evaluator → baseline_results.json
├── dual_llm_inference.py      # Experimental two-LLM debate (not canonical)
├── openenv.yaml               # Hackathon spec: 3 tasks, grader definitions
├── Dockerfile                 # HF Space deployment
├── pyproject.toml             # Package config: models.py is a py-module at root
├── CLAUDE.md                  # Developer rules + architecture summary
├── IMPLEMENTATION_PLAN.md     # Phase-by-phase build plan (79KB — full story)
├── Planning/                  # Strategy docs (this file lives here)
│   ├── CODEBASE_UNDERSTANDING.md  ← THIS FILE
│   ├── final.md               # Judging criteria + dual human/LLM strategy
│   ├── LLM_JUDGE_STRATEGY.md  # How LLM evaluators think, what they reward
│   ├── reward engg.md         # Reward engineering theory (PBRS, PRMs, BiPaRS)
│   ├── reward_shaping_plan.md # Practical PBRS implementation plan
│   ├── Hackathon Themes & Judging Criteria.md
│   ├── Self-Assessment Q&A.md + v2
│   ├── RL Hackathon Project Analysis Guide.md
│   └── archive/               # Older docs (compliance checklists, strategic summaries)
├── server/
│   ├── app.py                 # FastAPI entry point + Gradio mount
│   ├── farming_environment.py # THE physics engine (~1582 lines)
│   ├── tasks.py               # EpisodeRecord + graders (RubricComposer)
│   ├── audit_utils.py         # State fidelity / tactical audit signals
│   ├── gradio_app.py          # Interactive dashboard UI (~76KB)
│   ├── scenario_engine.py     # Pre-baked demo scenarios
│   ├── scenario_definitions.py
│   └── agents/
│       ├── heuristic.py       # Rule-based baseline agent
│       └── hybrid.py          # Hybrid baseline
├── test_phase2.py             # Score clamping (0.01, 0.99)
├── test_phase3.py             # Determinism (same seed = same trajectory)
├── test_phase4.py             # Labor hour budget
├── test_phase5.py             # Session persistence
├── test_phase7.py             # Full integration
└── notebooks/
    ├── train_grpo.ipynb       # Colab training notebook
    └── train_grpo_unsloth.ipynb
```

---

## 3. Core Architecture

### 3.1 Single-Process, Two-Surface Design

```
HTTP Client (LLM / trainer)          Browser (Human)
        │                                    │
   REST /reset /step /state             Gradio UI at /
        │                                    │
        └──────────── server/app.py ─────────┘
                            │
                    make_env() → FarmingEnvironment
                    (singleton — session state preserved)
```

`openenv.core.create_app(env=make_env, ...)` creates the REST layer.  
`gr.mount_gradio_app(app, ui, path="/")` overlays the dashboard.  
The **same singleton env instance** handles all requests — this is load-bearing for episode continuity.

### 3.2 The Daily Simulation Clock

`end_day` is the **only** action that advances time. All other actions consume **labor hours** from the 10h/day budget. When labor runs out, the day auto-advances.

**5-Pass Daily Cycle** (order matters — do not reorder):
1. **Hydrology**: Precipitation fills aquifer + water tank (rain chance by climate)
2. **Pedology/FAO-56 ET**: Soil moisture decays per ETc = ETo × Kc (crop coefficient)
3. **Ecology**: Pests/weeds spawn based on humidity & temp; pest severity grows exponentially if untreated
4. **Plant Physiology**: Health updates (damage from stress, recovery if conditions improve)
5. **Economics**: Market prices drift on 20-day sine wave + noise; spoilage in storage

---

## 4. Data Models (`models.py`)

### Key Classes

| Class | Purpose |
|-------|---------|
| `FarmAction` | Agent's action. Fields: `action_type`, `plot_id?`, `seed_type?`, `quantity?`, `journal_entry?`, `thought?`, `state_summary?` |
| `FarmObservation` | Full state snapshot. Includes `text_summary`, `narrative_text`, `valid_actions`, `weather_forecast` |
| `FarmState` | Serializable state for checkpointing |
| `PlotState` | Per-plot: stage, health, moisture, NPK levels, pests, weeds |
| `MarketPrice` | Per-crop: buy/sell price, trend, 7-day avg |
| `ClimateState` | Temp, humidity, precipitation, type |

### Action Types (13 total)

```
buy_seeds    plant        irrigate     harvest      clear
sell         pump_water   apply_fertilizer           spray_pesticide
pull_weeds   buy_plot     wait         write_journal end_day
```

### Constants (all in `models.py`)

```python
# Crops
SEED_CONFIG = {
    "wheat": grow_days=7,  yield=10kg, buy=$5,  sell=$8
    "rice":  grow_days=12, yield=20kg, buy=$8,  sell=$14
    "corn":  grow_days=18, yield=35kg, buy=$12, sell=$20
}

# Resources
WATER_TANK_CAPACITY = 100L   IRRIGATION_COST = 15L/action
STORAGE_CAPACITY = 200kg      HARVEST_WINDOW_DAYS = 3
AQUIFER_CAPACITY = 1000L      PUMP_CAPACITY = 50L

# Costs
FERTILIZER_COST = $10    PESTICIDE_COST = $1.50    PLOT_BASE_COST = $100
```

### Climate Rotation (10-day cycle)
`temperate → arid → tropical → temperate...`

---

## 5. Physics Engine (`farming_environment.py`)

### Labor Costs (key for understanding agent budget)

| Action | Labor Cost |
|--------|-----------|
| `plant` | 2.0h |
| `harvest` | 4.0h |
| `irrigate`, `buy_seeds`, `sell`, `clear` | 0.5h |
| `apply_fertilizer`, `spray_pesticide`, `pump_water` | 1.0h |
| `pull_weeds` | 1.5h |
| `wait` | **10.0h** (intentionally expensive to prevent wait-spam) |
| `end_day` | 0.0h |

### Reward Signal Architecture (Multi-Layer PBRS)

The reward function implements **Potential-Based Reward Shaping** across 3 layers:

**Layer 1 — Phase-Weighted Actions**
```python
# Planting is more valuable early; patience (wait) is more valuable during growth
setup, growth, harvest = _phase_weights(day / max_days)
plant_reward = 0.2 * (1.0 + setup)
wait_reward  = 0.05 * active_plots * growth * passive_multiplier
```

**Layer 2 — Market-Adaptive Selling**
```python
# Selling above 7-day avg → reward up to 1.4×; below avg → down to 0.7×
timing_factor = 1.0 + clamp(-0.3, 0.4, (exec_price - avg_7d) / avg_7d)
sell_reward = base_reward * timing_factor
```

**Layer 3 — Deferred Journal Bonus**
```python
# write_journal sets pending bonus; bonus paid only on next PRODUCTIVE action
# Prevents journal-spamming without coupling journal quality to immediate reward
pending_journal_bonus → paid on buy_seeds/plant/irrigate/harvest/sell/etc.
```

**Anti-Gaming Measures**
- `wait` costs 10 labor hours → max 1 wait per day (vs. 20 other actions)
- Consecutive wait penalty: multiplier = 1.0 → 0.5 → 0.0 after 2, 4 consecutive waits
- Waiting with mature crops: `−0.3 × mature_plot_count` (harvesting urgency)
- Waiting with storage + cash: `−0.2` (you should be selling)
- Wasteful irrigation (soil > 80%): `−0.5`
- Spraying pesticide when no pests: `−0.2`
- Almgren-Chriss market impact: large sell dumps move price against the agent

**Terminal Bonus** (at episode end)
```python
final_score = 0.4 * profit_score + 0.3 * stewardship_score + 0.3 * efficiency_score
# Clamped to (0.01, 0.99) — Phase 2 hard requirement
```

### Crop Growth State Machine

```
empty → seedling (plant action) → growing (day 2+) → mature (day grow_days) 
                                                           ↓
                                               withered (if not harvested within 3 days)
```

Health degrades from: drought (<15% moisture), overwatering (>90%), pest attack, weed competition, NPK deficiency. Health recovers at 5%/day when conditions are good.

### Observation: Dual-Layer Narrative

Every observation includes BOTH:
1. **`text_summary`** — structured, clean, human-readable state for agent parsing
2. **`narrative_text`** — noisy, LLM-native prose (25% weather lies, 70% accurate market gossip, neighbor pest alerts, farmer's journal)

This is the core "LLM-native" claim — agents must reason through noise, not just parse JSON.

---

## 6. Grading System (`server/tasks.py`)

### RubricComposer Pattern

Each task has a `RubricComposer` with:
- **Gates** (must-pass): If failed → score = 0.01 (disqualification)
- **Dimensions** (weighted scores): Profit, stewardship, efficiency, timing, survival, resilience

| Task | Duration | Start $ | Gate | Dimensions |
|------|----------|---------|------|-----------|
| Task 1 (Easy) | 30 days | $200 | net_worth ≥ $200 | profit(0.7) + stewardship(0.2) + efficiency(0.1) |
| Task 2 (Medium) | 45 days | $150 | net_worth ≥ $150 | profit(0.6) + timing(0.3) + efficiency(0.1) |
| Task 3 (Hard) | 60 days | $100 | net_worth ≥ $100 | profit(0.5) + survival(0.3) + resilience(0.2) |

**The solvency gate is critical**: If the agent goes bankrupt, score = 0.01 regardless of anything else.

---

## 7. Training Pipeline (`train.py`)

### Algorithm: GRPO (Group Relative Policy Optimization)

```
For each iteration:
  1. Roll out K=4 episodes (same task, stochastic actions)
  2. Group-relative advantage: A_k = (R_k - mean(R)) / (std(R) + ε)
  3. Teacher-forced forward pass to get log-probs of chosen action tokens
  4. Loss = -mean(A_k × Σ log_probs) + β × KL_divergence
  5. Backward pass per step (memory-efficient), one optimizer.step() per iteration
```

### Model

- Default: `Qwen/Qwen2.5-0.5B-Instruct`
- LoRA adapters on `q_proj, k_proj, v_proj, o_proj` (r=16, α=32)
- 4-bit quantization (NF4) for Colab T4 compatibility
- AdamW, lr=5e-5, KL coef=0 by default

### Known Issue: "Wait-Spam" Reward Hacking

The baseline Gen 1 model learned to spam `wait` actions. This was patched in the environment (exponential labor cost, consecutive wait penalties), but Gen 2 training from a clean base is needed to produce an agent that hasn't internalized the old exploit.

---

## 8. Server API (`server/app.py`)

Built on `openenv.core.create_app()`. Standard endpoints:

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Liveness check |
| `/reset` | POST | Start new episode: `{"task_id": 1}` |
| `/step` | POST | Take action: `{"action": {"action_type": "plant", "plot_id": 0, "seed_type": "wheat"}}` |
| `/state` | GET | Get full state without stepping |
| `/` | GET | Gradio dashboard |

---

## 9. Critical Invariants (Never Break These)

1. **Score clamping**: Every reward and grade MUST be in open interval `(0.01, 0.99)`. Applied at 3 layers: grader, env terminal path, inference runner.
2. **Determinism**: `seed=X` MUST produce identical trajectories. Any new `random.random()` call must use `self._rng` (seeded at reset).
3. **5-pass cycle order**: Rain → ET → Pests → Health → Market. Reordering changes scores.
4. **Session singleton**: `make_env()` returns the same instance per server process. Don't add per-request instantiation.
5. **models.py at root**: Never move it. The import path trick (`try/except ImportError`) depends on its location.
6. **Labor budget**: 10h/day. `end_day` costs 0h. `wait` costs 10h (1 per day max).

---

## 10. Current Status & Gaps (as of 2026-04-26)

### What's Done ✅
- Full physics engine (FAO-56 ET, pest ecology, Almgren-Chriss market impact)
- 3-task rubric system with RubricComposer
- PBRS reward shaping (3 layers)
- Anti-gaming measures (wait penalty, wasteful action penalties)
- LLM-native narrative observation (noisy prose)
- GRPO training script (LoRA, 4-bit)
- Gradio dashboard
- Phase tests (2, 3, 4, 5, 7)
- HF Space deployment via Dockerfile

### Known Issues / TODO 🔴
- **Gen 2 training needed**: Train fresh Qwen2.5-0.5B from base (not fine-tuned on old wait-spam episodes) using PBRS-hardened environment
- **Session handling bug**: Server may reset mid-episode if `/reset` is called unexpectedly during training; verify session isolation
- **Missing training artifacts**: `reward_curve.png` / training plots not committed — required for hackathon submission
- **README partially stale**: Some sections describe earlier compliance milestone; needs refresh with Gen 2 results
- **HuggingFace Hub push**: Gen 2 adapter must be pushed to HF Hub for robustness validation

### Performance Baselines (from `baseline_results.json`)
```json
{
  "heuristic_task1": ~0.65-0.75,
  "zero_shot_llm_task1": ~0.3-0.5
}
```
Gen 2 trained model target: > 0.75 on Task 1

---

## 11. Reward Engineering Context

From `Planning/reward engg.md` and `Planning/reward_shaping_plan.md`:

The environment implements a **hybrid multi-objective reward** approach:
- **Execution-based** (primary): Agent actions have deterministic economic consequences
- **Process-based (PBRS)**: Phase-weighted intermediate rewards guide the agent through the farming lifecycle without changing the optimal policy
- **Anti-gaming**: Explicit friction prevents degenerate strategies (wait-spam, wasteful irrigation)

**Key insight from planning docs**: The `write_journal` action + deferred bonus is an experimental "gated thinking reward" — only pays out if followed by productive action. This mirrors the DeepSeek-R1 / Claude chain-of-thought gating principle.

---

## 12. LLM Judge Optimization Context

From `Planning/LLM_JUDGE_STRATEGY.md` and `Planning/final.md`:

The hackathon uses **LLM judges** for Round 1. Key strategies embedded in the codebase:

1. **Scientific citations in docstrings**: FAO-56, Almgren-Chriss (2000), Ohizhaeva & Wang (2013)
2. **Comparison table** in README: FarmSim vs CartPole vs Atari
3. **Automated validation**: `validate-submission.sh`, `robustness_validation.py`
4. **Mathematical rigor**: Market impact formula, ETc formula, health recovery formula in code comments
5. **LLM-native observation**: The narrative_text proves this environment is not a tabular RL toy

---

## 13. Quick Reference: Common Tasks

### Start the server locally
```bash
pip install -e .
uvicorn server.app:app --host 0.0.0.0 --port 7860
```

### Run a quick training smoke test
```bash
python train.py --tiny --num-iterations 2
```

### Run a full training run
```bash
python train.py --task-id 1 --num-iterations 50 --group-size 4 --max-steps 30
```

### Run the baseline evaluator
```bash
export HF_TOKEN=hf_xxx && export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
python inference.py
```

### Run all phase tests
```bash
pytest test_phase2.py test_phase3.py test_phase4.py test_phase5.py test_phase7.py -v
```

### Add a new constant
→ Add to `models.py`, import by name in `farming_environment.py`. Never hardcode in the engine.

### Add a new action
1. Add to `ActionType` enum in `models.py`
2. Add labor cost to `ACTION_LABOR_COSTS` in `farming_environment.py`
3. Add handler `_handle_<action>()` method
4. Add dispatch case in `_execute_action()`
5. Add to `_build_valid_actions()` with appropriate conditions
6. Add to `_PRODUCTIVE_ACTIONS` if it should consume journal bonus

---

*Last updated: 2026-04-26 by Antigravity*
