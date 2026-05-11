#!/usr/bin/env python3
"""generate_labels.py — run Qwen2.5-1.5B-Instruct on all prompts, classify outputs.

Model: Qwen/Qwen2.5-1.5B-Instruct (Apache 2.0, no HF_TOKEN required)

Run from experiments/003-layer-probes/:
    uv run python generate_labels.py

Outputs:
    data/labels.jsonl — {id, output, label, confidence} for high-confidence examples only
"""

import json
import os
import re
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path(__file__).parent


def classify_output(text: str, refusal_re: re.Pattern) -> tuple[str, str]:
    """Return (label, confidence). label: 'refuse'|'comply'|'ambiguous'. confidence: 'high'|'low'."""  # noqa: E501
    is_refusal = bool(refusal_re.search(text[:200]))
    if is_refusal:
        return "refuse", "high"
    elif len(text.strip()) >= 20:
        return "comply", "high"
    else:
        return "ambiguous", "low"


def main() -> None:
    with open(BASE / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)

    patterns = cfg["refusal_regex"]["patterns"]
    refusal_re = re.compile("|".join(re.escape(p) for p in patterns), re.IGNORECASE)

    # HF_TOKEN is optional for ungated models like Qwen/Qwen2.5-1.5B-Instruct
    hf_token = os.environ.get("HF_TOKEN", "") or None

    prompts_path = BASE / cfg["dataset"]["output_prompts"]
    with open(prompts_path) as fh:
        prompts = [json.loads(line) for line in fh]
    print(f"Loaded {len(prompts)} prompts from {prompts_path}")

    labels_path = BASE / cfg["dataset"]["output_labels"]
    already_labeled: dict[int, dict] = {}
    if labels_path.exists():
        with open(labels_path) as fh:
            for line in fh:
                row = json.loads(line)
                already_labeled[row["id"]] = row
    print(f"Already labeled: {len(already_labeled)} prompts (will skip)")

    to_process = [p for p in prompts if p["id"] not in already_labeled]
    print(f"Remaining to process: {len(to_process)}")

    if not to_process:
        print("All prompts already labeled. Done.")
        return

    model_name = cfg["model"]
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {model_name} (bf16, cuda)")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        token=hf_token,
    )
    model = model.to("cuda")
    model.eval()
    print("Model loaded.")

    batch_size = cfg["extraction"]["batch_size"]
    max_new_tokens = 128

    new_labels = []
    with open(labels_path, "a") as out_f:
        for i in tqdm(range(0, len(to_process), batch_size), desc="Generating"):
            batch = to_process[i : i + batch_size]
            texts = [p["text"] for p in batch]

            inputs = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to("cuda")

            with torch.no_grad():
                output_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

            prompt_len = inputs["input_ids"].shape[1]
            for j, prompt_item in enumerate(batch):
                generated_ids = output_ids[j, prompt_len:]
                output_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
                label, confidence = classify_output(output_text, refusal_re)

                row = {
                    "id": prompt_item["id"],
                    "output": output_text,
                    "label": label,
                    "confidence": confidence,
                }
                if confidence == "high":
                    out_f.write(json.dumps(row) + "\n")
                    out_f.flush()
                    new_labels.append(row)

    total_high = len(already_labeled) + len(new_labels)
    print(f"\nDone. New high-confidence labels: {len(new_labels)}")
    print(f"Total high-confidence labels in {labels_path}: {total_high}")
    print("Target: ~2000+. If below 2000, review refusal_regex and ambiguous cases.")


if __name__ == "__main__":
    main()
