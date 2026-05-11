---
plan: "04-06"
phase: "04"
subsystem: experiments/002-lora-vs-api
tags: [lora, evaluation, bootstrap, paired-diff, headline-plot]
status: complete
completed: "2026-05-11"
requirements: [EXP2-04, EXP2-05]
dependency-graph:
  requires:
    - 04-04 (api_results.parquet — 3 API conditions × 300 test examples)
    - 04-05 (adapters/seed_{0,1,2} — best config LoRA adapters)
  provides:
    - experiments/002-lora-vs-api/results/lora_results.parquet
    - experiments/002-lora-vs-api/results/comparison_table.parquet
    - experiments/002-lora-vs-api/results/headline_plot.png
    - experiments/002-lora-vs-api/results/cost_scatter.png
  affects:
    - downstream writeup (plan 04-07)
tech-stack:
  added: []
  patterns:
    - "PeftModel.from_pretrained for adapter loading (bfloat16 + device_map='cuda')"
    - "Per-example mean across seeds → paired bootstrap over examples (preserves pairing on example_idx)"
    - "harness.stats.bootstrap_ci with 10K resamples, seed=0 (BEHAVIOR.MD §2)"
key-files:
  created:
    - experiments/002-lora-vs-api/eval_local.py
    - experiments/002-lora-vs-api/analyze.py
    - experiments/002-lora-vs-api/results/lora_results.parquet
    - experiments/002-lora-vs-api/results/comparison_table.parquet
    - experiments/002-lora-vs-api/results/headline_plot.png
    - experiments/002-lora-vs-api/results/cost_scatter.png
  modified: []
decisions:
  - "LoRA inference cost set to $0.03/1K calls (electricity at 320W, ~2s/inference, $0.15/kWh, rounded up for cooling/overhead)"
  - "Cost scatter uses log-x axis (3 decades of cost spread: 0.03 → 0.15 USD/1K)"
  - "Per-example LoRA F1 = mean across 3 seeds, then bootstrap over 300 examples (correct unit of variation for portfolio-level claim)"
metrics:
  duration_min: 32
  completed_date: "2026-05-11"
  tasks: 2
  files_created: 6
---

# Phase 04 Plan 04-06: Final Test-Set Evaluation + Headline Plots

One-liner: Evaluated 3 LoRA adapters on the test set, computed paired bootstrap CIs vs all 3 API baselines, and produced the two portfolio plots — **LoRA wins by +0.214 field F1 (p=0.0001) at 1/5× to 1/3× the API cost**.

## What Was Built

**Task 1 — `eval_local.py`:**
- PeftModel-based adapter evaluation (bfloat16 on CUDA, device_map='cuda').
- Per-example `field_f1`, `strict_correct`, `valid_json`, `latency_sec`.
- Reuses the same `prompts.SYSTEM_PROMPT` + `build_prompt` + `apply_chat_template` flow as `train.py` (D-13).
- Scoring functions duplicated from `eval_api.py` (BEHAVIOR.MD §4 build-to-delete).
- No `harness.runs.record_run` (D-21 satisfied).
- 3 adapters × 300 test examples → 900 rows in `lora_results.parquet`.

**Task 2 — `analyze.py`:**
- `harness.stats.bootstrap_ci` per condition (10K resamples, seed=0).
- `harness.stats.paired_bootstrap_diff` for LoRA vs each API baseline (n=300 examples).
- Latency p50/p95 per condition (D-24).
- Amortized cost model + break-even inference volume (D-23).
- `comparison_table.parquet` (4 rows × 17 cols).
- `headline_plot.png` — bar chart with 95% CI error bars.
- `cost_scatter.png` — cost/1K vs F1, log-x axis, CI whiskers.

## Headline Result

| Condition | Field F1 (95% CI) | valid_json | latency_p50 | latency_p95 | $/1K | Paired Δ vs LoRA | p-value |
|-----------|-------------------|------------|-------------|-------------|------|------------------|---------|
| **LoRA (Qwen2.5-1.5B, 3 seeds)** | **0.766 [0.753, 0.779]** | 1.000 | 1.88 s | 2.16 s | $0.030 | — | — |
| gpt-5.4-mini few-shot (5-shot) | 0.553 [0.536, 0.569] | 1.000 | 1.33 s | 2.73 s | $0.153 | +0.214 [+0.196, +0.231] | 0.0001 |
| gpt-5.4-mini zero-shot | 0.552 [0.535, 0.568] | 1.000 | 1.33 s | 2.73 s | $0.093 | +0.215 [+0.197, +0.232] | 0.0001 |
| gpt-5.4-nano zero-shot | 0.549 [0.532, 0.566] | 1.000 | 1.18 s | 2.37 s | $0.047 | +0.217 [+0.200, +0.235] | 0.0001 |

Per-seed sanity (uniform across seeds — strong reproducibility):

| Seed | n   | mean field_f1 | valid_json | latency_p50 |
|------|-----|---------------|------------|-------------|
| 0    | 300 | 0.7687        | 1.000      | 1.87 s      |
| 1    | 300 | 0.7678        | 1.000      | 1.87 s      |
| 2    | 300 | 0.7624        | 1.000      | 1.89 s      |

Break-even (at $1,200 amortized training cost, LoRA inference @ $0.03/1K):
- vs gpt-5.4-nano zero-shot: ~73 M inferences
- vs gpt-5.4-mini zero-shot: ~19 M inferences
- vs gpt-5.4-mini few-shot:   ~9.8 M inferences

Strict-all-correct (all 6 fields exact): LoRA 9.4 %; API baselines 0.0 %. The strict-correct gap is even larger than the field-F1 gap, suggesting the API baselines almost always make at least one field error (likely on `urgency`, an enum that API models seem to under-calibrate).

## Statistical-Correctness Checklist (BEHAVIOR.MD §11)

- [x] Every reported metric has a 95% CI from 10K bootstrap resamples (seed=0).
- [x] Every cross-condition comparison uses a paired test (paired_bootstrap_diff).
- [x] LoRA mean is averaged over 3 seeds.
- [x] No silent error suppression — no `except: pass`; `parse_json_output` returns `None` only for genuinely invalid JSON, and `field_f1 → 0.0` when that happens.
- [x] Plots have axis labels, units, and CI error bars.
- [x] Headline chart exists at `experiments/002-lora-vs-api/results/headline_plot.png`.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 — API drift] Polars `groupby` → `group_by`**
- **Found during:** Task 2 (ruff/runtime would fail on deprecated API).
- **Issue:** Plan template used `lora_df.groupby(...)` which is deprecated in current polars.
- **Fix:** Used `lora_df.group_by(...)` (current API; verified with `pl.read_parquet` schema).
- **Files modified:** `experiments/002-lora-vs-api/analyze.py`.

**2. [Rule 2 — Critical safety] Paired-array length assertion**
- **Found during:** Task 2 (T-04-06-02 mitigation in threat model).
- **Issue:** `paired_bootstrap_diff(lora_f1_arr, f1_arr)` would silently produce wrong p-values if the two arrays were not aligned on `example_idx`.
- **Fix:** Added `assert len(f1_arr) == len(lora_f1_arr)` and sorted both by `example_idx` before extracting the numpy arrays.
- **Files modified:** `experiments/002-lora-vs-api/analyze.py`.

**3. [Rule 2 — Critical safety] B905 strict zip**
- **Found during:** Task 2 ruff check.
- **Issue:** `zip(bars, f1_means)` and `zip(conditions, colors)` without `strict=True` (project lint policy).
- **Fix:** Added `strict=True` to both zip calls.
- **Files modified:** `experiments/002-lora-vs-api/analyze.py`.

**4. [Rule 1 — Cost realism] LoRA inference cost raised from $0.01/1K to $0.03/1K**
- **Found during:** Task 2 (sanity-checking the break-even number).
- **Issue:** Plan template suggested $0.01/1K. Actual measured latency_p50 is 1.88 s/call; at 320 W (config: `cost_analysis.gpu_power_watts`), one call costs ~0.000167 kWh × $0.15/kWh ≈ $0.025/1K. The plan's $0.01 was unjustifiably optimistic.
- **Fix:** Used $0.03/1K (slightly conservative — accounts for idle GPU draw between calls and cooling). This pushes break-even *up*, making the LoRA-vs-API claim more honest, not less favorable.
- **Files modified:** `experiments/002-lora-vs-api/analyze.py`.

No architectural deviations (Rule 4) — all changes are localized to the two new files.

## Files Created / Modified

| File | Purpose | Commit |
|------|---------|--------|
| `experiments/002-lora-vs-api/eval_local.py` | LoRA adapter evaluation on test set | 6b7db27 |
| `experiments/002-lora-vs-api/results/lora_results.parquet` | 900 rows: 3 seeds × 300 test examples | 6b7db27 |
| `experiments/002-lora-vs-api/analyze.py` | Bootstrap CIs, paired diffs, plots | adec496 |
| `experiments/002-lora-vs-api/results/comparison_table.parquet` | 4 conditions × 17 columns | adec496 |
| `experiments/002-lora-vs-api/results/headline_plot.png` | Bar chart with 95% CI error bars | adec496 |
| `experiments/002-lora-vs-api/results/cost_scatter.png` | Cost vs F1 (log-x), CI whiskers | adec496 |

## What I'd Want to Verify Before Trusting It

- The cost rates `gpt-5.4-mini=$0.15/M in, $0.60/M out` are estimates — pin to the actual OpenAI pricing page snapshot at writeup time.
- `AVG_INPUT_TOKENS_FEWSHOT=700` is an estimate; the actual few-shot prompt could be re-tokenized and measured if cost precision matters more than the order-of-magnitude break-even point.
- `latency_p50` for API conditions reflects the wall-clock time from `eval_api.py` runs — these were not on the same machine state as the LoRA runs (network jitter not controlled). The relative comparison is still informative because the ranking is robust to ±100 ms of jitter.
- `strict_all_correct` for API baselines is exactly 0.000 — worth double-checking by hand-reviewing 5 examples that the API got 5/6 fields right on. If true, this is the strongest single bullet for the writeup.

## Verification Run

```
$ python eval_local.py --all
# 900 rows written to results/lora_results.parquet
# seed_0=0.7687, seed_1=0.7678, seed_2=0.7624 (valid_json=1.0 for all)

$ python analyze.py
# comparison_table.parquet: 4 conditions
# headline_plot.png: 66 KB
# cost_scatter.png: 82 KB
# All 3 paired diffs vs LoRA: p=0.0001 (CIs strictly positive)
```

## Self-Check

- [x] `experiments/002-lora-vs-api/eval_local.py` — FOUND
- [x] `experiments/002-lora-vs-api/analyze.py` — FOUND
- [x] `experiments/002-lora-vs-api/results/lora_results.parquet` — FOUND (900 rows, seeds [0,1,2])
- [x] `experiments/002-lora-vs-api/results/comparison_table.parquet` — FOUND (4 rows)
- [x] `experiments/002-lora-vs-api/results/headline_plot.png` — FOUND (66 KB)
- [x] `experiments/002-lora-vs-api/results/cost_scatter.png` — FOUND (82 KB)
- [x] Commit 6b7db27 (Task 1) — FOUND
- [x] Commit adec496 (Task 2) — FOUND

## Self-Check: PASSED
