"""GSM8K task loader and scorer for Experiment 001 — Quantization Cliff.

Loader: load_gsm8k(seed, n) -> list[dict] with keys: id, question, gold, prompt
Scorer: score_gsm8k(output, gold) -> float — exact match on last number
"""

from __future__ import annotations

import re

import numpy as np
from prompts import format_gsm8k_prompt


def load_gsm8k(seed: int, n: int = 200) -> list[dict]:
    """Load n GSM8K test examples, sampled deterministically by seed.

    Returns a list of dicts with keys:
      id (int): 0-indexed sample position
      question (str): the math problem text
      gold (str): the numeric answer extracted after ####
      prompt (str): ChatML-formatted prompt for raw llama.cpp completion
    """
    from datasets import load_dataset

    ds = load_dataset("gsm8k", "main", split="test", trust_remote_code=True)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(ds), size=n, replace=False).tolist()
    samples = []
    for i, idx in enumerate(indices):
        ex = ds[idx]
        gold_match = re.search(r"####\s*([\d,\-]+)", ex["answer"])
        gold = gold_match.group(1).replace(",", "") if gold_match else ""
        samples.append(
            {
                "id": i,
                "question": ex["question"],
                "gold": gold,
                "prompt": format_gsm8k_prompt(ex["question"]),
            }
        )
    return samples


def score_gsm8k(output: str, gold: str) -> float:
    """Extract the last number from output and compare to gold. Exact match.

    Returns 1.0 if the last number found in output equals gold, else 0.0.
    Returns 0.0 on empty output or no numbers found.
    """
    numbers = re.findall(r"-?[\d,]+(?:\.\d+)?", output.replace(",", ""))
    pred = numbers[-1] if numbers else ""
    return float(pred == gold)
