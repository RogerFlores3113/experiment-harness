# CLAUDE.md — LLM Evaluation Harness

## Project Behavior

All detailed behavioral rules, operating principles, statistical correctness checklist, style conventions, and file layout are defined in `BEHAVIOR.MD`. Read that file first before any task in this repo. It is authoritative.

## GSD Workflow

This project uses GSD (Get Shit Done) for planning and execution.

**Planning artifacts** (local-only, not committed):
- `.planning/PROJECT.md` — project context and requirements
- `.planning/REQUIREMENTS.md` — v1 requirements with REQ-IDs
- `.planning/ROADMAP.md` — 5-phase roadmap
- `.planning/STATE.md` — current phase and progress

**Phase order:**
1. Harness & Setup (critical path — nothing else can run without it)
2. Experiment 001 — Quantization Cliff (local, validates harness)
3. Experiment 003 — Layer Probes (portfolio differentiator — ships before Exp 002)
4. Experiment 002 — LoRA vs API (most complex, highest spend — last)
5. Portfolio (README + Quarto site)

**Workflow commands:**
- `/gsd-discuss-phase N` — gather context before planning
- `/gsd-plan-phase N` — create execution plan
- `/gsd-execute-phase N` — execute the plan
- `/gsd-progress` — check current state

**Mode:** YOLO — auto-approve, don't ask before acting on tasks within the current phase.

## Subagent Preferences

- Sequential over parallel subagents (reduces cache reads)
- Fewer subagents is better when the domain is already well-understood
- After research is distilled into a plan, remove research files from `.planning/`

## Testing

Minimal test suite only — sanity checks, not comprehensive coverage. The harness is a personal tool, not a shipped library. Stats module and config hashing are the priority (they affect result credibility).
