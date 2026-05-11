---
language: en
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
  - lora
  - peft
  - information-extraction
  - structured-output
---

# Qwen2.5-1.5B Email Extraction LoRA

LoRA adapter for structured extraction from customer support emails into a 6-field
JSON schema (`customer_name`, `issue_category`, `urgency`, `primary_request`,
`mentioned_products`, `sentiment`). Fine-tuned on a synthetic 2,000-example dataset
using `trl.SFTTrainer` with `completion_only_loss=True`.

This is the **seed_0** adapter from a 3-seed final run; val losses across the three
seeds were 0.0886, 0.0880, 0.0890 (tight agreement).

## Performance

- **Field F1 (test set, n=300):** 0.766 [95% CI: 0.753, 0.779] — mean across 3 seeds,
  10K bootstrap resamples (seed=0)
- **Strict all-correct rate:** 9.4% (vs. 0.0% for `gpt-5.4-mini` zero-shot)
- **Paired diff vs. `gpt-5.4-mini` zero-shot:** +21.5 field-F1 points (p ≈ 0.0001)
- **Valid-JSON rate:** 100%
- **Latency:** p50 1.88 s, p95 2.16 s on RTX 4080 Super (bf16)

## Training Config

- Base model: `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- LoRA rank: 16, alpha: 32, dropout: 0.05
- Target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (all linear layers)
- Training: 3 epochs, lr 2e-4, batch_size 4, grad_accum 4 (effective batch 16), cosine LR, bf16
- Loss: completion-only (assistant tokens only)
- Seed: 0

## Reproduce

```bash
git clone <repo>
cd experiment-harness/experiments/002-lora-vs-api
python eval_local.py --adapter path/to/this/adapter
```

Full experiment writeup: `experiments/002-lora-vs-api/writeup.qmd`
(portfolio link to be added after Phase 5 rendering).

## Limitations

- Trained on fully synthetic data; real customer emails may have noise, typos, and
  jargon not seen in training.
- One narrow task — does not generalize to other extraction schemas.
- Single base-model family — Qwen2.5-1.5B-specific.

## Citation

Part of the LLM Evaluation Harness portfolio project, Experiment 002 (2026-05).
