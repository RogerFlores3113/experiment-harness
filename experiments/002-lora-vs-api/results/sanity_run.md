# Sanity Run — Experiment 002 (LoRA vs API)

Plan: `04-03`. Date: 2026-05-10.

Purpose: verify the training pipeline (LoRA + SFTTrainer with completion-only loss)
makes progress in 100 steps and the model can still generate valid JSON. This is
kill criterion K-01 (PROJECT-EXP2.md Part 9).

## Setup

- Base model: `Qwen/Qwen2.5-1.5B-Instruct` (commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- LoRA: r=16, alpha=32, dropout=0.05, target_modules = q/k/v/o/gate/up/down_proj (D-07)
- Training: per_device_batch=4, grad_accum=4, lr=2e-4, bf16, seed=0, max_steps=100 (D-08)
- Loss masking: `completion_only_loss=True` (Part 12 critical pitfall)
- Data: 200 examples from train split (subset for speed)
- Hardware: NVIDIA RTX 4080 SUPER, 16 GB VRAM
- Run wall-clock: ~11 min 17 s

## Result: PASS

| Metric                   | Value    |
|--------------------------|----------|
| First logged loss (step 10)  | 1.4627   |
| Last logged loss (step 100)  | 0.0925   |
| Loss decreased?              | **yes** |
| Sample JSON valid?           | **yes** |
| OOM?                         | no       |
| NaN loss observed?           | no       |

### Loss curve (per logging_step=10)

| step | loss   |
|------|--------|
| 10   | 1.4627 |
| 20   | 0.5160 |
| 30   | 0.4352 |
| 40   | 0.3451 |
| 50   | 0.2515 |
| 60   | 0.1893 |
| 70   | 0.1454 |
| 80   | 0.1117 |
| 90   | 0.1003 |
| 100  | 0.0925 |

Monotonic decrease across the entire 100 steps. The first-step loss is the
pre-fine-tune baseline of Qwen2.5-1.5B-Instruct on the extraction format
(loss masked to assistant tokens). The order-of-magnitude drop (1.46 → 0.09)
is consistent with the model rapidly memorizing JSON schema and field
ordering on the 200-example subset and is expected behavior at this scale.

### Sample generation (post-100-step adapter)

Prompt: `"Hi, I need to cancel my subscription. Name: Test User."`

```json
{"customer_name": "Test User", "issue_category": "account", "urgency": 3,
 "primary_request": "Cancel subscription and receive a refund.",
 "mentioned_products": [], "sentiment": "neutral"}
```

- All 6 schema fields present, types match.
- `customer_name` extracted correctly from the prompt body.
- `issue_category=account` is a defensible label (`billing` also acceptable;
  cancellation is borderline). Final eval on test set will quantify field
  accuracy with bootstrap CI — not done here.

## Decisions for downstream plans

- Configuration is unchanged: full 04-05 sweep proceeds with the canonical
  D-07 / D-08 hyperparameters.
- VRAM was not pressured by the r=16 config at batch=4 / grad_accum=4
  on this 200-example subset. No need to drop batch size or use QLoRA.
- Full-dataset run wall-clock will be on the order of `(epochs × steps_per_epoch)`
  scaling from this 100-step subset run; budget for ~3 hours over the whole
  rank+lr sweep is consistent with D-09's estimate.

## Artifacts

- `results/sanity_run.json` — machine-readable: loss_log, first/last loss,
  loss_decreased flag, sample generation, JSON validity.
- `results/training_log.jsonl` — not written by the sanity path
  (`run_sanity_check` uses an in-memory callback only). Full training runs
  produced by `run_training()` write per-step entries here.
