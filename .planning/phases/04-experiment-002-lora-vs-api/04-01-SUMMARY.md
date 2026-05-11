---
phase: "04"
plan: "04-01"
subsystem: experiments/002-lora-vs-api
tags: [scaffold, config, prompts, seeds, lora, api-baselines]
requires: []
provides:
  - "experiments/002-lora-vs-api/config.yaml (canonical hyperparameters)"
  - "experiments/002-lora-vs-api/prompts.py (build_prompt, build_few_shot_prompt, FEW_SHOT_POOL, SYSTEM_PROMPT)"
  - "experiments/002-lora-vs-api/data/seeds.json (30 seed emails with ground truth)"
  - "exp002 optional dependency group (trl)"
  - "experiments/002-lora-vs-api/runs/ gitignored"
affects:
  - pyproject.toml
  - .gitignore
tech_stack:
  added: ["trl>=0.13.0"]
  patterns: ["yaml.safe_load configs", "plain-text JSON prompting", "experiment-scoped data/ negation in .gitignore"]
key_files:
  created:
    - experiments/002-lora-vs-api/config.yaml
    - experiments/002-lora-vs-api/prompts.py
    - experiments/002-lora-vs-api/data/seeds.json
    - experiments/002-lora-vs-api/results/.gitkeep
    - experiments/002-lora-vs-api/adapters/.gitkeep
  modified:
    - pyproject.toml
    - .gitignore
decisions:
  - "Plain-text JSON prompting for ALL conditions (D-12) — no structured outputs API; fair LoRA vs API comparison"
  - "Shared prompts.py template imported by both eval_local.py and eval_api.py (D-13) — format-neutral"
  - ".gitignore negates global data/ rule for experiments/002-lora-vs-api/data/ — extraction.jsonl and seeds.json must be committed"
  - "30 hand-crafted seeds covering all 5 issue categories (billing, technical, account, shipping, other) with varied style, domain, urgency"
metrics:
  duration_minutes: 4
  tasks_completed: 3
  completed_date: "2026-05-10"
requirements: [EXP2-01, EXP2-02]
---

# Phase 04 Plan 04-01: Experiment 002 Scaffold Summary

Scaffolded Experiment 002 (LoRA vs API) with canonical config.yaml (Qwen2.5-1.5B-Instruct base, LoRA r=16/alpha=32 on 7 target modules, 3 epochs bf16 lr=2e-4, three API baselines), shared prompts.py for format-neutral comparison, and 30 hand-crafted seed emails for dataset generation.

## What Was Built

**Task 1 — pyproject.toml and .gitignore (commit d916887)**
- Added `[project.optional-dependencies] exp002 = ["trl>=0.13.0"]` (peft and datasets already in core deps).
- Added `experiments/002-lora-vs-api/runs/` to .gitignore (training checkpoints, large).
- `uv sync` resolves cleanly with trl installed.

**Task 2 — config.yaml + directory scaffold (commit 00a9d9d)**
- Created `experiments/002-lora-vs-api/{data,results,adapters}/` with `.gitkeep` in results/ and adapters/.
- Canonical config.yaml with all D-06 through D-23 hyperparameters:
  - `base_model: Qwen/Qwen2.5-1.5B-Instruct` (SHA pinned from Phase 3 cache)
  - LoRA: r=16, alpha=32, 7 target modules (attention + MLP), dropout=0.05
  - Training: 3 epochs, batch=4, grad_accum=4 (effective 16), lr=2e-4, cosine, bf16
  - Splits: 70/15/15 stratified by issue_category, seed=0
  - Sweep: sanity 100 steps, ranks [8,16,32], lrs [1e-4, 2e-4, 5e-4]
  - Final: 3 seeds [0,1,2]
  - API baselines: gpt-5.4-mini zero-shot, gpt-5.4-mini 5-shot, gpt-5.4-nano zero-shot (all temp=0)
  - Metrics: field_f1 primary, strict_all_correct secondary, valid_json_rate tertiary
  - Bootstrap: 10000 resamples, seed=0, 95% CI

**Task 3 — prompts.py + seeds.json (commit 30934b9)**
- `prompts.py` exports:
  - `SYSTEM_PROMPT` (string)
  - `SCHEMA_DOC` (6-field schema documentation embedded in prompts)
  - `build_prompt(email_text)` for zero-shot
  - `build_few_shot_prompt(email_text, examples)` for N-shot
  - `FEW_SHOT_POOL: list[dict]` (populated at runtime by eval_api.py)
- `data/seeds.json`: exactly 30 seed emails, each with `email` + `extraction` ground truth.
  - All 5 categories covered: billing, technical, account, shipping, other
  - Style varies: formal, frustrated, brief, verbose, typo-filled, polite, urgent (ALL-CAPS)
  - Urgency spread: 1-5 across seeds
  - Sentiment mix: positive, neutral, negative
- ruff format + check pass.

## Verification Results

| Check | Result |
| --- | --- |
| `grep exp002 pyproject.toml` | match (line 30) |
| `grep 002-lora-vs-api/runs .gitignore` | match (line 37) |
| `yaml.safe_load(config.yaml)` schema asserts | OK (r=16, alpha=32, 7 modules, epochs=3, bf16) |
| `len(seeds) == 30` | OK |
| All 30 seeds: 6-field schema, valid enums, urgency 1-5 | OK |
| `ruff check prompts.py` | All checks passed |
| `prompts.build_prompt` / `build_few_shot_prompt` callable | OK |
| `uv sync` exit 0 | OK |

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 — Blocking] .gitignore negation for experiments/002-lora-vs-api/data/**
- **Found during:** Task 3 commit
- **Issue:** Top-level `data/` gitignore rule (line 11) prevented committing `experiments/002-lora-vs-api/data/seeds.json`. The plan noted this conflict but only specified adding `runs/` to .gitignore, not the data/ negation override needed to actually commit the seeds file.
- **Fix:** Added `!experiments/002-lora-vs-api/data/` after the runs/ rule so experiment-scoped data files are committable (including future extraction.jsonl).
- **Files modified:** `.gitignore`
- **Commit:** 30934b9

**2. [Rule 1 — Style] SYSTEM_PROMPT line length**
- **Found during:** Task 3 ruff check
- **Issue:** SYSTEM_PROMPT used a single-line `"""\\ ... \\"""` form that exceeded 100-char line limit (E501).
- **Fix:** Reformatted to implicit-concatenated parenthesized string literal across three lines. Semantically identical.
- **Files modified:** `experiments/002-lora-vs-api/prompts.py`
- **Commit:** 30934b9

## Commits

| Task | Description | Commit |
| --- | --- | --- |
| 1 | pyproject.toml exp002 + gitignore runs/ | d916887 |
| 2 | config.yaml + directory scaffold | 00a9d9d |
| 3 | prompts.py + seeds.json + gitignore negation | 30934b9 |

## Self-Check: PASSED

- `experiments/002-lora-vs-api/config.yaml` FOUND
- `experiments/002-lora-vs-api/prompts.py` FOUND
- `experiments/002-lora-vs-api/data/seeds.json` FOUND
- `experiments/002-lora-vs-api/results/.gitkeep` FOUND
- `experiments/002-lora-vs-api/adapters/.gitkeep` FOUND
- Commit d916887 FOUND in git log
- Commit 00a9d9d FOUND in git log
- Commit 30934b9 FOUND in git log
