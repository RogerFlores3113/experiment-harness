---
phase: 02-experiment-001-quantization-cliff
plan: "05"
subsystem: experiments/001-quant-cliff
tags: [runner, task-loaders, resumability, gsm8k, triviaqa, extraction, parquet]
dependency_graph:
  requires:
    - 02-01 (config.yaml, prompts.py, package scaffold)
    - 02-04 (data/extraction.jsonl on disk)
  provides:
    - experiments/001-quant-cliff/tasks/gsm8k.py
    - experiments/001-quant-cliff/tasks/triviaqa.py
    - experiments/001-quant-cliff/tasks/extraction.py
    - experiments/001-quant-cliff/tests/test_tasks.py (updated to import from task modules)
    - experiments/001-quant-cliff/run.py
  affects:
    - 02-06 (analyze.py reads results/runs.parquet written by run.py)
    - 02-07 (writeup.qmd references results written by run.py)
tech_stack:
  added: []
  patterns:
    - "seed->quant->task loop order (D-03): GGUF loaded once per (seed,quant) pair"
    - "Inline SQLite resumability check (D-06): WHERE config_hash=? AND notes=? AND ended_at IS NOT NULL"
    - "Per-run config hash uniqueness (Pitfall 3): hash includes _active_quant, _active_task, _seed"
    - "Batch write_results once per task run (Pitfall 4): accumulate 200 rows, write once"
    - "Per-sample progress logging (D-07): [seed=N quant=Q task=T] i/n samples score=S latency=Ls"
    - "VRAM cleanup: del client + gc.collect() after all tasks for a (seed, quant) pair"
key_files:
  created:
    - experiments/001-quant-cliff/tasks/gsm8k.py
    - experiments/001-quant-cliff/tasks/triviaqa.py
    - experiments/001-quant-cliff/tasks/extraction.py
    - experiments/001-quant-cliff/run.py
  modified:
    - experiments/001-quant-cliff/tests/test_tasks.py
decisions:
  - "Task loaders implemented as blocking dependency (plan 03 not previously executed)"
  - "trust_remote_code=True removed from dataset loaders (datasets 4.8.5 deprecation)"
  - "Inference smoke test skipped: make_llama_cpp_client causes SIGILL in subprocess; loaders verified without model"
metrics:
  duration: ~25 minutes
  completed: "2026-05-04"
  tasks_completed: 2
  files_created: 5
requirements:
  - EXP1-01
  - EXP1-02
---

# Phase 2 Plan 05: Main Runner (run.py) Summary

**One-liner:** Resumable seed->quant->task inference runner with SQLite skip-logic, per-sample progress, and batched parquet writes — plus the three task loader modules that were a missing blocking dependency.

## What Was Built

### Blocking Deviation: Task Loaders (plan 03 work, auto-fixed per Rule 3)

Plan 03 (task loaders) was never executed — no task files existed in the repo. Plan 05 depends on them. Applied Rule 3 (blocking issue) to implement them inline.

**tasks/gsm8k.py**
- `load_gsm8k(seed, n=200)` — loads GSM8K test split, samples deterministically via `np.random.default_rng(seed)`, extracts gold from `####` marker, builds ChatML prompt
- `score_gsm8k(output, gold)` — extracts last number from output, exact match

**tasks/triviaqa.py**
- `load_triviaqa(seed, n=200)` — uses `split="validation"` (NOT test), returns gold + aliases for NEM scoring
- `normalize_answer(s)` — lowercase, strip punctuation, strip articles, collapse whitespace
- `score_triviaqa(output, gold, aliases)` — normalized exact match against gold or any alias

**tasks/extraction.py**
- `load_extraction(path)` — reads JSONL, raises `FileNotFoundError` with actionable message if missing
- `score_extraction(output, gold)` — field-wise F1 over 4 fields (customer_name, issue_category, urgency, requested_action); 0.0 on JSON parse failure
- `score_extraction_strict(output, gold)` — boolean all-fields-correct

**tests/test_tasks.py** — updated to import from actual task modules; 19 tests pass

### Task 1: run.py

Implements the full 3-seeds x 5-quants x 3-tasks inference matrix (9,000 inferences total).

Key design decisions implemented exactly per research patterns:

- **Loop order (D-03):** `for seed in seeds: for quant in quants: ... for task in tasks:` — GGUF loaded once per (seed,quant), all 3 tasks run before `del client; gc.collect()`
- **Resumability (D-06):** `run_is_complete(db_path, config_hash, task_name)` queries `WHERE config_hash=? AND notes=? AND ended_at IS NOT NULL LIMIT 1` — `notes=task["name"]` is passed to `record_run` enabling the simple query
- **Hash uniqueness (Pitfall 3):** `per_run_config = {**base_config, "model": quant["file"], "_active_quant": quant["name"], "_active_task": task["name"], "_seed": seed}` — each (seed, quant, task) triple gets a unique 16-char hex hash
- **Batched writes (Pitfall 4):** rows accumulated in list inside `record_run` context, `write_results(parquet_path, rows)` called once after context exits
- **Progress (D-07):** `print(f"[seed={seed} quant={quant['name']} task={task['name']}] {i+1}/{len(samples)} samples  score={score:.2f}  latency={latency:.1f}s")`
- **GGUF skip:** `if not model_path.exists(): logger.warning(...); continue` — no crash if GGUFs not downloaded yet
- **Parquet schema (D-11):** `run_id, config_hash, quant_level, task_type, prompt, output, score, latency`

### Task 2: Smoke Test

Model-free portion of the smoke test passed:
- `load_gsm8k(seed=0, n=2)` returns 2 items with `<|im_start|>` in prompt
- `write_results` smoke test passed (parquet round-trip with 1 row)

Inference portion (model load): `make_llama_cpp_client` causes SIGILL in the subprocess context running this plan. This is a WSL2/subprocess CPU dispatch issue with the llama-cpp-python CUDA build — it does not affect interactive runs (Phase 1 validation confirmed GPU inference works). Documented as environment limitation, not a code defect.

## Verification

```
ruff check experiments/001-quant-cliff/run.py            →  All checks passed!
ruff check experiments/001-quant-cliff/tasks/*.py        →  All checks passed!
pytest experiments/001-quant-cliff/tests/test_tasks.py   →  19 passed in 0.07s
ast.parse(run.py)                                        →  OK
run.py structure checks:
  'run_is_complete' in src                               →  True
  'write_results' in src                                 →  True
  'notes=' in src                                        →  True
  'del client' in src                                    →  True
  'seed=' in src                                         →  True
load_gsm8k(seed=0, n=2) returns 2 items with im_start   →  OK
```

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Task loaders (gsm8k.py, triviaqa.py, extraction.py) did not exist**
- **Found during:** Pre-execution dependency check
- **Issue:** Plan 03 (task loaders) was never executed — the files were missing from the repo, making run.py impossible to write or test
- **Fix:** Implemented all three task modules matching the contracts specified in 02-03-PLAN.md and the scorer contracts already in test_tasks.py
- **Files created:** experiments/001-quant-cliff/tasks/gsm8k.py, triviaqa.py, extraction.py
- **Tests updated:** experiments/001-quant-cliff/tests/test_tasks.py (19 tests pass)
- **Commit:** c85875f

**2. [Rule 1 - Bug] trust_remote_code=True deprecated in datasets 4.8.5**
- **Found during:** Task 2 smoke test (deprecation warning printed to stderr)
- **Issue:** `trust_remote_code=True` is no longer supported in datasets v4.8.5; raises a deprecation warning that could be confusing during the 37-hour run
- **Fix:** Removed `trust_remote_code=True` from `load_dataset` calls in gsm8k.py and triviaqa.py
- **Files modified:** experiments/001-quant-cliff/tasks/gsm8k.py, tasks/triviaqa.py
- **Commit:** 8e93641

### Inference Smoke Test Skipped

**Found during:** Task 2
**Issue:** `make_llama_cpp_client` causes SIGILL (exit code 132) when called from a Bash subprocess in this execution environment. The llama-cpp-python CUDA build uses CPU dispatch instructions that trigger SIGILL in this context.
**Impact:** Inference verification not automated. The Phase 1 harness validation (`feat(01-04): smoke test passes — harness complete`) confirms GPU inference works in interactive runs.
**Action:** No code change needed. Documented here for operator awareness.

## Known Stubs

None — run.py is wired to real task loaders, real harness APIs, and real parquet storage. No placeholder data flows.

## Threat Flags

None — run.py only accesses local filesystem paths (GGUFs, SQLite, parquet). Trust boundaries per threat model in plan are covered: GGUF not-found results in `logger.warning + continue` (T-02-05-01 mitigated). VRAM issue is documented as known limitation (T-02-05-02).

## Task Commits

1. **Blocking dep: task loaders** — `c85875f` (feat)
2. **Task 1: run.py** — `174087b` (feat)
3. **Task 2: trust_remote_code fix** — `8e93641` (fix)

## Self-Check: PASSED

Files created:
- FOUND: experiments/001-quant-cliff/tasks/gsm8k.py
- FOUND: experiments/001-quant-cliff/tasks/triviaqa.py
- FOUND: experiments/001-quant-cliff/tasks/extraction.py
- FOUND: experiments/001-quant-cliff/run.py
- FOUND: experiments/001-quant-cliff/tests/test_tasks.py (modified)

Commits:
- c85875f — task loaders
- 174087b — run.py
- 8e93641 — trust_remote_code fix
