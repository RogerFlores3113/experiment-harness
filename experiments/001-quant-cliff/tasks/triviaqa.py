"""TriviaQA task loader and scorer for Experiment 001 — Quantization Cliff.

Loader: load_triviaqa(seed, n) -> list[dict] with keys: id, question, gold, aliases, prompt
Scorer: score_triviaqa(output, gold, aliases) -> float — normalized exact match

CRITICAL: Uses split="validation" — the test split has all answers as "<unk>".
"""

from __future__ import annotations

import re
import string

import numpy as np
from prompts import format_triviaqa_prompt


def normalize_answer(s: str) -> str:
    """Standard TriviaQA/SQuAD normalization.

    Lowercases, strips punctuation, strips leading articles (a/an/the),
    and collapses whitespace.
    """
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def load_triviaqa(seed: int, n: int = 200) -> list[dict]:
    """Load n TriviaQA validation examples, sampled deterministically by seed.

    Uses split="validation" — NEVER split="test" (test answers are all "<unk>").

    Returns a list of dicts with keys:
      id (int): 0-indexed sample position
      question (str): the trivia question
      gold (str): pre-normalized gold answer (normalized_value)
      aliases (list[str]): acceptable alternative answers (normalized_aliases)
      prompt (str): ChatML-formatted prompt for raw llama.cpp completion
    """
    from datasets import load_dataset

    ds = load_dataset("trivia_qa", "rc.nocontext", split="validation", trust_remote_code=True)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(ds), size=n, replace=False).tolist()
    samples = []
    for i, idx in enumerate(indices):
        ex = ds[idx]
        gold = ex["answer"]["normalized_value"]
        aliases = ex["answer"]["normalized_aliases"]
        samples.append(
            {
                "id": i,
                "question": ex["question"],
                "gold": gold,
                "aliases": aliases,
                "prompt": format_triviaqa_prompt(ex["question"]),
            }
        )
    return samples


def score_triviaqa(output: str, gold: str, aliases: list[str]) -> float:
    """Normalized exact match against gold answer or any acceptable alias.

    Returns 1.0 if normalized output matches gold or any alias, else 0.0.
    """
    pred = normalize_answer(output.strip())
    return float(
        pred == normalize_answer(gold) or any(pred == normalize_answer(a) for a in aliases)
    )
