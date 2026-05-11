---
phase: 05-portfolio
plan: "01"
subsystem: portfolio-site
tags: [quarto, site-scaffold, gitignore, author-fix]
dependency_graph:
  requires: []
  provides: [quarto-install, site-scaffold, gitignore-site-site]
  affects: [site/_quarto.yml, site/index.qmd, .gitignore, versions.md, experiments/002-lora-vs-api/writeup.qmd]
tech_stack:
  added: [Quarto 1.9.37]
  patterns: [tarball-install, quarto-website-project]
key_files:
  created:
    - site/_quarto.yml
    - site/index.qmd
  modified:
    - versions.md
    - .gitignore
    - experiments/002-lora-vs-api/writeup.qmd
decisions:
  - Installed Quarto via tarball (not snap) per D-01 — WSL2 path confinement forbids snap
  - Fixed author name in source writeup before copy (D-10) — eliminates discrepancy permanently
  - Exp 001 TL;DR left as [TBD] placeholder per plan — Phase 2 must complete before fill-in
metrics:
  duration: "~15 minutes"
  completed: "2026-05-11"
  tasks_completed: 3
  tasks_total: 3
  files_modified: 5
---

# Phase 5 Plan 01: Quarto Install and Site Scaffold Summary

Quarto 1.9.37 installed via Linux AMD64 tarball to `~/.local/bin/quarto` (symlink into `~/opt/quarto-1.9.37/bin/quarto`); `quarto check` passes; Quarto website project scaffolded at `site/` with navbar linking to all three experiments.

## Tasks Completed

| Task | Name | Commit | Files |
|------|------|--------|-------|
| 1 | Install Quarto 1.9.37 and record version | 9de510e | versions.md |
| 2 | Gitignore site/_site/ and fix exp-002 author | df8ba1c | .gitignore, experiments/002-lora-vs-api/writeup.qmd |
| 3 | Scaffold site/ with _quarto.yml and index.qmd | 322ae0c | site/_quarto.yml, site/index.qmd |

## Quarto Install Details

- **Version:** 1.9.37
- **Binary path:** `~/.local/bin/quarto` (symlink → `~/opt/quarto-1.9.37/bin/quarto`)
- **Install method:** Tarball from GitHub releases (linux-amd64, 131 MB)
- **PATH:** `~/.profile` already contained `~/.local/bin` PATH entry — no modification needed
- **quarto check result:** All checks passed (Pandoc 3.8.3, Dart Sass 1.87.0, Deno 2.4.5, Typst 0.14.2)

## Files Created

### site/_quarto.yml
Minimal Quarto website project config per D-03:
- `project.type: website`
- `project.output-dir: _site`
- Navbar with Home + all three experiment links (`experiments/001/index.qmd`, `experiments/002/index.qmd`, `experiments/003/index.qmd`)
- `format.html`: `toc: true`, `code-fold: true`

### site/index.qmd
Landing page with:
- Thesis prose about confidence-interval methodology
- Live site link: `https://rflores3113.github.io/experiment-harness/`
- Per-experiment TL;DR bullets with actual numbers for Exp 002 and Exp 003
- Exp 001 TL;DR: `[TBD — fill after Phase 2 completes]` placeholder

## Author Fix (one-line diff)

`experiments/002-lora-vs-api/writeup.qmd` line 4:
- Before: `author: "Ricardo Flores"`
- After: `author: "Rafael Flores"`

No other lines changed. Fix applied to source file so it propagates automatically when Plan 04 copies the writeup to `site/experiments/002/index.qmd`.

## Deviations from Plan

None — plan executed exactly as written.

## Known Stubs

- `site/index.qmd` Exp 001 TL;DR: `[TBD — fill after Phase 2 completes]` — intentional placeholder per plan spec. Will be resolved in Plan 04 after Phase 2 (Exp 001) writeup is complete.

## Threat Flags

None — Phase 5 is documentation/rendering only. No new network endpoints, auth paths, file access patterns, or schema changes introduced.

## Self-Check: PASSED

- `site/_quarto.yml` exists: FOUND
- `site/index.qmd` exists: FOUND
- `quarto --version` = 1.9.37: VERIFIED
- `quarto check` exit 0: VERIFIED
- `grep -Fx "site/_site/" .gitignore`: 1 match
- `grep -c "Ricardo Flores" experiments/002-lora-vs-api/writeup.qmd`: 0
- `grep -F "Quarto | 1.9.37" versions.md`: 1 match
- Commits 9de510e, df8ba1c, 322ae0c: present in git log
