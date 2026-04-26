# FarmSimulation — Training Space

GRPO v2 training for FarmSimulation RL environment.

## Structure (mirrors SinghHSA/Training HF Space)

```
training/
├── notebooks/
│   └── train_grpo_v2.ipynb   ← Run this in JupyterLab
├── server/
│   └── tasks.py              ← Episode grading functions
├── models.py                 ← Pydantic schemas + constants
├── train_grpo_v2.py          ← Full training script
└── requirements.txt          ← Dependencies
```

## Quick Start

1. Upload all files to `SinghHSA/Training` HF Space
2. Open JupyterLab → `notebooks/train_grpo_v2.ipynb`
3. Set `FARMING_ENV_URL` in Cell 3 to your FarmSim Space URL
4. Run all cells in order
5. Uncomment `trainer.train()` in Cell 12

## Key Improvements (v2 over v1)

| | v1 | v2 |
|--|--|--|
| Model | Qwen2.5-0.5B | Qwen2.5-1.5B |
| Task | Task 1 (easy) | Task 2 (market timing) |
| Group size K | 4 | 8 |
| Episode completion | LLM (slow) | Heuristic (100× faster) |
| Wait reward | Sometimes positive | Always negative |
| System prompt | Generic | Context-engineered with priority rules |
