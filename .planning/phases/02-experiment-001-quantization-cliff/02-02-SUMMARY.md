---
phase: 02-experiment-001-quantization-cliff
plan: "02"
subsystem: models
tags: [gguf, huggingface, sha256, download, reproducibility]

requires:
  - phase: 01-harness-and-setup
    provides: validated llama-cpp-python CUDA build and harness infrastructure

provides:
  - models/download_ggufs.py — idempotent GGUF download script for all 5 Qwen2.5-7B quant levels
  - models/SHA256SUMS — SHA-256 fingerprint per GGUF (written by script after download)

affects:
  - 02-03 (runner) needs all 5 GGUFs present in models/
  - versions.md requires SHA256SUMS reference per D-02

tech-stack:
  added: []
  patterns:
    - "Idempotent download: skip if file exists, always rewrite SHA256SUMS after download"
    - "8MB-chunked hashlib.sha256 for multi-GB files without memory OOM"
    - "sha256sum format: 64-char hex + two spaces + filename, one line per file"

key-files:
  created:
    - models/download_ggufs.py
  modified: []

key-decisions:
  - "Force-added models/download_ggufs.py with git add -f (models/ is gitignored for weights but script must be committed)"
  - "Script writes SHA256SUMS only after all downloads complete, not incrementally"

patterns-established:
  - "Pattern: models/ directory holds both gitignored GGUFs and committed scripts/SHA256SUMS — use git add -f for non-weight files"

requirements-completed:
  - EXP1-01

duration: ~5min (Task 1 only; Task 2 is human-verify checkpoint)
completed: PARTIAL — stopped at checkpoint Task 2 (human-verify)
---

# Phase 2 Plan 02: GGUF Download Script — PARTIAL SUMMARY

**Idempotent download script for 5 Qwen2.5-7B-Instruct GGUFs from bartowski/HuggingFace, with SHA-256 checksumming anchored to models/SHA256SUMS**

## Status: PAUSED AT CHECKPOINT

This plan stopped at Task 2 (`checkpoint:human-verify`). Task 1 is complete and committed.
The plan will resume after the user runs `download_ggufs.py` and reports the outcome.

## Performance

- **Duration:** ~5 min (Task 1 only)
- **Started:** 2026-05-04T15:49:00Z
- **Completed:** PARTIAL — awaiting checkpoint approval
- **Tasks completed:** 1 of 2
- **Files created:** 1

## Accomplishments

- `models/download_ggufs.py` written, ruff-clean, and committed
- Script handles idempotency (skip if file exists), disk space warning (<35 GB), chunked SHA-256 hashing, and SHA256SUMS write in sha256sum format
- Verified: `file exists`, `grep -c SHA256SUMS` = 2, `grep -c bartowski` = 2, ruff check passes

## Task Commits

1. **Task 1: Write download_ggufs.py** — `ecd60f7` (feat)

## Files Created

- `models/download_ggufs.py` — Idempotent GGUF downloader; downloads 5 Qwen2.5-7B quants from bartowski repo, writes models/SHA256SUMS after all downloads complete

## Decisions Made

- Force-added `models/download_ggufs.py` with `git add -f` because `models/` is entirely gitignored (for GGUF weights), but the script and future SHA256SUMS file must be committed per D-10
- Script writes SHA256SUMS only after all 5 downloads complete (not incrementally) so the file is always consistent

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Used `git add -f` to stage models/download_ggufs.py**
- **Found during:** Task 1 commit
- **Issue:** `models/` is gitignored entirely (for large GGUF weights), causing `git add` to fail
- **Fix:** `git add -f models/download_ggufs.py` — script is code, not a weight file, and must be committed
- **Files modified:** N/A (staging only)
- **Verification:** `git status` shows file staged and committed cleanly
- **Committed in:** ecd60f7 (Task 1 commit)

---

**Total deviations:** 1 auto-fixed (Rule 3 - blocking git add)
**Impact on plan:** Necessary workaround; no scope creep. The gitignore pattern will also need `-f` for SHA256SUMS when the checkpoint resumes.

## Issues Encountered

None during Task 1.

## Checkpoint: Task 2 — Run download and verify GGUFs + SHA256SUMS

**Status:** Awaiting human action

The script is ready. The user must:
1. Run: `.venv/bin/python models/download_ggufs.py` (from repo root, ~34 GB, may take several hours)
2. Verify 5 GGUF files appear with expected sizes
3. Verify `models/SHA256SUMS` has 5 lines with 64-char hashes
4. Update `versions.md` to reference `models/SHA256SUMS` (per D-02)
5. Run FP16 smoke test (use `context_length=2048` first per Pitfall 5)

Resume signal: `approved` (or `approved fp16-oom` if FP16 OOMs at 4096 context)

## Next Phase Readiness

After checkpoint approval:
- `models/SHA256SUMS` must be committed with `git add -f models/SHA256SUMS`
- `versions.md` must be updated with SHA256SUMS reference and committed
- Then 02-03 (runner scaffold) can proceed

---
*Phase: 02-experiment-001-quantization-cliff*
*Partial — stopped at checkpoint Task 2*
*Date: 2026-05-04*
