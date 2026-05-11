# Sweep Notes — Experiment 002 (Phase 04-05)

## Rank Sweep Results (lr=2e-4, seed=0)

| r | val_loss | val_f1 |
|---|----------|--------|
| 8 | 0.0895 | 0.8044 |
| 16 | 0.0886 | 0.8083 |
| 32 | 0.0912 | 0.8067 |

**Best r:** 16

## LR Sweep Results (r=16, seed=0)

| lr | val_loss | val_f1 |
|----|----------|--------|
| 1e-04 | 0.1014 | 0.7861 |
| 2e-04 | 0.0884 | 0.8050 |
| 5e-04 | 0.0843 | 0.8033 |

**Best lr:** 2e-04

## Best Config

- r = 16
- lr = 2e-04
- val_f1 = 0.8050
- val set used: first 100 of 300 val examples (D-10)

## Kill Criteria Evaluation

### K-01 (Sanity run): PASSED
Sanity run completed in 04-03 (loss 1.46 -> 0.09, valid JSON). Continuing.

### K-02 (End of sweep): NOT TRIGGERED
- Best LoRA val_f1: 0.8050
- gpt-5.4-mini zero-shot val_f1 reference (from 04-04 test-set eval): ~0.55
- K-02 threshold: if best LoRA val_f1 is >10pp worse than API baseline, accept or switch to Llama 3.2 3B.
- Outcome: LoRA val_f1 (0.8050) is competitive with API baseline; proceeding to final 3-seed runs.
