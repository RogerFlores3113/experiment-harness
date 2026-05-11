"""Run base Qwen2.5-1.5B-Instruct zero-shot on 20 random test examples (D-04).

Writes results/contamination_check.json with accuracy, threshold flag, raw preds.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "data" / "splits.json"
DATA = ROOT / "data" / "extraction.jsonl"
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "contamination_check.json"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
N_SAMPLE = 20
SAMPLE_SEED = 42
CHANCE = 0.20  # 1 of 5 categories
THRESHOLD_ABOVE_CHANCE = 0.50  # from config.yaml

SYSTEM = (
    "You are a classifier. Given a customer support email, output ONLY the "
    "issue category as one word: billing, technical, account, shipping, or "
    "other."
)


def main() -> None:
    splits = json.loads(SPLITS.read_text())
    lines = DATA.read_text().strip().split("\n")
    examples = [json.loads(l) for l in lines]

    rng = random.Random(SAMPLE_SEED)
    test_sample = rng.sample(splits["test"], min(N_SAMPLE, len(splits["test"])))
    test_examples = [examples[i] for i in test_sample]

    print(f"Loading {MODEL_NAME} for contamination check (n={len(test_examples)})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    correct = 0
    results = []
    for ex in test_examples:
        messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"Email: {ex['email']}\nCategory:",
            },
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=10, do_sample=False
            )
        pred = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip().lower()
        gold = ex["extraction"]["issue_category"].lower()
        match = gold in pred
        correct += int(match)
        results.append({"gold": gold, "pred": pred, "match": match})

    accuracy = correct / len(test_examples)
    above_chance = accuracy - CHANCE
    contaminated = above_chance > THRESHOLD_ABOVE_CHANCE

    report = {
        "model": MODEL_NAME,
        "n_examples": len(test_examples),
        "sample_seed": SAMPLE_SEED,
        "accuracy": accuracy,
        "chance": CHANCE,
        "above_chance": above_chance,
        "threshold_above_chance": THRESHOLD_ABOVE_CHANCE,
        "contamination_flag": contaminated,
        "results": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(
        f"\nContamination check: accuracy={accuracy:.1%}, "
        f"above_chance={above_chance:.1%}, contaminated={contaminated}"
    )
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
