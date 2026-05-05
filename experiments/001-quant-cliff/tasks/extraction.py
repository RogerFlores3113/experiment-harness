"""Extraction task loader and scorer for Experiment 001 — Quantization Cliff.

Loader: load_extraction(path) -> list[dict] with keys: id, email, gold, prompt
Scorer: score_extraction(output, gold) -> float — field-wise F1 over 4 fields
"""

from __future__ import annotations

import json
from pathlib import Path

from prompts import format_extraction_prompt

_FIELDS = ["customer_name", "issue_category", "urgency", "requested_action"]


def load_extraction(path: Path) -> list[dict]:
    """Load the synthetic extraction dataset from a JSONL file.

    Reads path line by line, parsing each line as JSON.

    Returns a list of dicts with keys:
      id (int): 0-indexed position
      email (str): the customer support email text
      gold (dict): gold extraction with keys customer_name, issue_category,
                   urgency, requested_action
      prompt (str): ChatML-formatted prompt for raw llama.cpp completion

    Raises:
      FileNotFoundError: if path does not exist (with actionable message)
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Extraction dataset not found: {path}. Run generate_extraction.py first."
        )

    samples = []
    with path.open() as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            email_text = ex["email"]
            samples.append(
                {
                    "id": i,
                    "email": email_text,
                    "gold": ex["gold"],
                    "prompt": format_extraction_prompt(email_text),
                }
            )
    return samples


def score_extraction(output: str, gold: dict) -> float:
    """Field-wise accuracy averaged over 4 fields.

    Parses output as JSON; returns 0.0 on JSONDecodeError.
    Compares each of the 4 fields as strings (lowercased, stripped).
    Returns the fraction of fields that match (0.0, 0.25, 0.5, 0.75, or 1.0).
    """
    try:
        pred = json.loads(output.strip())
    except json.JSONDecodeError:
        return 0.0
    field_scores = [
        float(str(pred.get(f, "")).strip().lower() == str(gold.get(f, "")).strip().lower())
        for f in _FIELDS
    ]
    return sum(field_scores) / len(field_scores)


def score_extraction_strict(output: str, gold: dict) -> float:
    """All-fields-correct boolean scorer.

    Returns 1.0 only if all 4 fields match (score_extraction == 1.0), else 0.0.
    """
    return float(score_extraction(output, gold) == 1.0)
