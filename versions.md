# versions.md — Reproducibility Fingerprint

**Captured:** 2026-05-04

## Hardware

| Component | Value |
|-----------|-------|
| GPU | NVIDIA GeForce RTX 4080 SUPER |
| VRAM | 16 GB (16375 MiB reported) |
| Compute Capability | 8.9 |
| Driver version | 596.36 |
| CUDA runtime | 12.8 (via ollama bundled libs: libcudart.so.12.8.90) |

## Software

| Package | Version | Notes |
|---------|---------|-------|
| Python | 3.12.3 | WSL2 Ubuntu |
| torch | 2.11.0+cu128 | CUDA build from pytorch.org/whl/cu128; `torch.cuda.is_available()` = True |
| llama-cpp-python | 0.3.22 | Pre-built cu124 wheel from abetlen.github.io/llama-cpp-python/whl/cu124 |
| llama.cpp commit | 63d93d17336e41e4cc73a64451e5b1d2477abdb1 | vendor/llama.cpp submodule in llama-cpp-python v0.3.22 (ggml-org/llama.cpp, ~b9002, 2026-05-02) |
| transformers | 5.7.0 | HuggingFace transformers |
| openai | 2.33.0 | Responses API used (client.responses.create) |
| polars | 1.40.1 | Parquet I/O |
| numpy | 2.4.4 | Bootstrap statistics |
| uv | 0.9.15 | Dependency manager |

## CUDA Validation

- llama-cpp-python GPU inference: **CONFIRMED**
- `ggml_cuda_init` found **1 CUDA device** on validation run (Total VRAM: 16375 MiB)
- Test model: `qwen2.5-0.5b-instruct-q4_k_m.gguf`
- Model source: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (HuggingFace Hub)
- Model SHA-256: `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`
- Inference test: `n_gpu_layers=-1` (full GPU offload), output generated successfully

## Experiment 003 — Layer-wise Linear Probes

| Component | Value |
|-----------|-------|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Model commit SHA | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| transformers | 4.51.3 |
| scikit-learn | 1.7.0 |
| Capture date | 2026-05-10 |

## Experiment 002 — LoRA vs API Baselines

| Component | Version | Notes |
|-----------|---------|-------|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | shared with Exp 003 cache |
| peft | 0.19.1 | LoRA adapter wrapper |
| trl | 1.4.0 | `SFTTrainer` with `completion_only_loss=True` |
| transformers | 5.7.0 | training + local inference |
| datasets | 4.8.5 | jsonl loader, train/val/test split |
| torch | 2.11.0+cu128 | bf16 LoRA training on RTX 4080 Super |
| openai | 2.33.0 | API baselines via Responses API (temperature=0) |
| Adapter repo | `rflores3113/qwen2.5-1.5b-email-extraction-lora` | https://huggingface.co/rflores3113/qwen2.5-1.5b-email-extraction-lora |
| Capture date | 2026-05-11 |

## Platform

| Field | Value |
|-------|-------|
| OS | WSL2 Ubuntu on Windows |
| Kernel | 6.6.87.2-microsoft-standard-WSL2 |
| Platform | x86_64 |

## Quarto (Phase 5 — Portfolio)

| Component | Version | Notes |
|-----------|---------|-------|
| Quarto | 1.9.37 | Linux AMD64 tarball from GitHub releases; installed to `~/.local/bin/quarto` (symlink into `~/opt/quarto-1.9.37/bin/quarto`) |
| Capture date | 2026-05-11 |
