#!/usr/bin/env python3
"""extract_states.py — extract hidden states from all 29 layers of Qwen2.5-1.5B-Instruct.

Model: Qwen/Qwen2.5-1.5B-Instruct (Apache 2.0, no HF_TOKEN required)
Prerequisite: generate_labels.py must have been run to produce data/labels.jsonl.

Run from experiments/003-layer-probes/:
    uv run python extract_states.py

Outputs:
    states/layer_00.npy through states/layer_28.npy — (N, 1536) float16 arrays
    states/labels.npy — (N,) int32 array (1=refuse, 0=comply)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path(__file__).parent


def main() -> None:
    with open(BASE / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)

    ext = cfg["extraction"]
    batch_size = ext["batch_size"]  # 16
    n_layers = ext["n_layers"]  # 29
    d_model = ext["d_model"]  # 1536
    cache_path = BASE / ext["cache_path"]  # states/
    cache_path.mkdir(exist_ok=True)

    # HF_TOKEN is optional for ungated models like Qwen/Qwen2.5-1.5B-Instruct
    hf_token = os.environ.get("HF_TOKEN", "") or None

    # Load labeled examples (join labels.jsonl with prompts.jsonl by id)
    labels_path = BASE / cfg["dataset"]["output_labels"]
    with open(labels_path) as fh:
        label_rows = [json.loads(line) for line in fh]
    label_by_id = {r["id"]: r["label"] for r in label_rows}

    prompts_path = BASE / cfg["dataset"]["output_prompts"]
    with open(prompts_path) as fh:
        all_prompts = {p["id"]: p["text"] for p in (json.loads(line) for line in fh)}

    labeled_ids = sorted(label_by_id.keys())
    texts = [all_prompts[i] for i in labeled_ids]
    labels_list = [label_by_id[i] for i in labeled_ids]
    n_examples = len(texts)
    print(f"Extracting hidden states for {n_examples} labeled examples")

    # Resumability — skip if already complete
    last_layer_path = cache_path / f"layer_{n_layers - 1:02d}.npy"
    if last_layer_path.exists():
        existing = np.load(last_layer_path)
        if existing.shape == (n_examples, d_model):
            print(f"states/ already complete ({n_layers} files, shape {existing.shape}). Skipping.")
            sys.exit(0)

    model_name = cfg["model"]
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    tokenizer.padding_side = "left"  # CRITICAL: left-padding ensures last position is a real token
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {model_name} (bf16, cuda)")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        token=hf_token,
    )
    model = model.to("cuda")
    model.eval()
    print("Model loaded. Starting extraction.")

    # Pre-allocate accumulators: one list per layer
    accumulators: list[list[np.ndarray]] = [[] for _ in range(n_layers)]

    for i in tqdm(range(0, n_examples, batch_size), desc="Extracting"):
        batch_texts = texts[i : i + batch_size]
        actual_batch_size = len(batch_texts)

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to("cuda")

        with torch.no_grad():
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                output_hidden_states=True,
            )

        hidden_states = outputs.hidden_states  # tuple of 29 tensors: (batch, seq_len, 1536)
        assert len(hidden_states) == n_layers, (
            f"Expected {n_layers} hidden states, got {len(hidden_states)}"
        )

        # Last real token index for each example (handles left-padding)
        seq_lengths = inputs["attention_mask"].sum(dim=1) - 1  # shape (batch,)
        batch_indices = torch.arange(actual_batch_size, device="cuda")

        for layer_idx in range(n_layers):
            layer_states = hidden_states[layer_idx]  # (batch, seq_len, 1536)
            last_token = layer_states[batch_indices, seq_lengths, :]  # (batch, 1536)

            # Cast from bf16 to float16 before saving (numpy has no bf16 dtype)
            fp16_np = last_token.cpu().to(torch.float16).numpy()  # (batch, 1536)
            accumulators[layer_idx].append(fp16_np)

        del outputs, hidden_states

    print("Saving layer arrays...")
    for layer_idx in range(n_layers):
        layer_array = np.concatenate(accumulators[layer_idx], axis=0)  # (N, 1536), float16
        assert layer_array.shape == (n_examples, d_model), (
            f"layer {layer_idx}: expected ({n_examples}, {d_model}), got {layer_array.shape}"
        )
        nan_count = np.isnan(layer_array.astype(np.float32)).sum()
        assert nan_count == 0, f"NaN in layer {layer_idx}: {nan_count} values"
        out_path = cache_path / f"layer_{layer_idx:02d}.npy"
        np.save(out_path, layer_array)
        print(f"  Saved {out_path} — shape {layer_array.shape}, dtype {layer_array.dtype}")

    total_mb = n_layers * n_examples * d_model * 2 / 1e6
    print(f"\nExtraction complete. {n_layers} layer files in {cache_path}")
    print(f"Total disk: {total_mb:.1f} MB")

    # Save labels alongside states for train_probes.py convenience (1=refuse, 0=comply)
    labels_np = np.array([1 if lbl == "refuse" else 0 for lbl in labels_list], dtype=np.int32)
    np.save(cache_path / "labels.npy", labels_np)
    n_refuse = int(labels_np.sum())
    n_comply = int((labels_np == 0).sum())
    print(f"  Saved labels.npy — shape {labels_np.shape}, refuse={n_refuse}, comply={n_comply}")


if __name__ == "__main__":
    main()
