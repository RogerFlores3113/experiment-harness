# LLM Evaluation Harness

Three rigorous LLM experiments with properly computed confidence intervals and published writeups.

**Live site:** https://rflores3113.github.io/experiment-harness/

## Experiments

### Exp 001 — Quantization Cliff

"Q4 is fine" holds: Q4_K_M is statistically indistinguishable from Q8_0 on math, factual QA, and structured extraction (n=600). The only significant cliff is TriviaQA at Q3_K_M (−3.2pp vs Q8_0, p=0.011); pre-registered hypothesis that math would degrade first was falsified.

[Writeup](https://rflores3113.github.io/experiment-harness/experiments/001/)

### Exp 002 — LoRA vs API

LoRA field F1=0.766 beats gpt-5.4-mini zero-shot by +0.214 (p=0.0001); break-even ~19M inferences at 2026 pricing.

[Writeup](https://rflores3113.github.io/experiment-harness/experiments/002/)

### Exp 003 — Layer Probes

Token embeddings alone capture 95% of best probe accuracy (70.0% vs peak 73.1% at layer 1); refusal is primarily lexical, not transformer-deep.

[Writeup](https://rflores3113.github.io/experiment-harness/experiments/003/)

## Tech Stack

Python 3.11+ · uv · polars · llama-cpp-python (CUDA) · transformers + peft · Quarto · SQLite

## How It Was Built

Each experiment starts with a pre-registered hypothesis and methodology before any data is touched. All reported metrics include 95% bootstrap confidence intervals from 10,000 resamples, and all comparisons use paired tests rather than independent ones. Full reproducibility is enforced mechanically: every run captures a git SHA, a content hash of the config that produced it, hardware fingerprint, and peak VRAM — stored alongside results in SQLite and Parquet. No cloud experiment trackers, no W&B, no external state.

## Reproduce

### Exp 001 — Quantization Cliff

```bash
# From repo root — reproduces the full experiment from scratch

# Step 1: Download GGUFs (~21 GB total: Q3_K_M through Q8_0; fp16 excluded)
python models/download_ggufs.py

# Step 2: Generate extraction dataset (~$0.50 OpenAI, one-time)
python experiments/001-quant-cliff/generate_extraction.py

# Step 3: Full inference run (4 quant levels on RTX 4080 Super)
uv run python experiments/001-quant-cliff/run.py

# Step 4: Compute statistics and generate plots
uv run python experiments/001-quant-cliff/analyze.py
```

### Exp 002 — LoRA vs API

```bash
git clone <repo_url>
cd experiment-harness
uv sync
cd experiments/002-lora-vs-api
python data/generate.py --n 2000
python train.py --sanity
python sweep.py
python run_final_seeds.py
python eval_api.py --condition all
python eval_local.py --all
python analyze.py
```

### Exp 003 — Layer Probes

```bash
cd experiments/003-layer-probes
uv run python prepare_data.py
uv run python generate_labels.py
uv run python extract_states.py
uv run python train_probes.py
uv run python analyze.py
```
