"""Extraction task loader and scorer for Experiment 001 — Quantization Cliff.

Loader: load_extraction(path) -> list[dict] with keys: id, email, gold, prompt
Scorer: score_extraction(output, gold) -> float — field-wise F1 over 4 fields
"""

from __future__ import annotations

import json
import re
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


_GRADED_FIELDS = ["customer_name", "issue_category", "urgency"]
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(output: str) -> dict | None:
    """Best-effort JSON extraction from a model output.

    Handles three common cases:
      1. Raw JSON: ``{...}``
      2. Fenced JSON: `````json\n{...}\n````` or
         `````\n{...}\n`````
      3. JSON embedded in surrounding prose: ``Here is the result: {...}``

    Returns the parsed dict, or None if no parseable JSON block is found.
    """
    s = output.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK_RE.search(output)
    if m is None:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def score_extraction(output: str, gold: dict) -> float:
    """Field-wise accuracy over the 3 constrained fields.

    Grades ``customer_name``, ``issue_category``, and ``urgency``.
    ``requested_action`` is excluded because the gold is free-form prose
    paraphrased by GPT-4o-mini at dataset generation time — there is no
    canonical string for an exact-match grader to target.

    Strips Markdown code fences before parsing (the model frequently wraps
    output in `````json ... ````` blocks).

    Returns the fraction of the 3 graded fields that match (0, 1/3, 2/3, or 1).
    """
    pred = _extract_json(output)
    if pred is None:
        return 0.0
    field_scores = [
        float(str(pred.get(f, "")).strip().lower() == str(gold.get(f, "")).strip().lower())
        for f in _GRADED_FIELDS
    ]
    return sum(field_scores) / len(field_scores)


def score_extraction_strict(output: str, gold: dict) -> float:
    """All-fields-correct boolean scorer.

    Returns 1.0 only if all 4 fields match (score_extraction == 1.0), else 0.0.
    """
    return float(score_extraction(output, gold) == 1.0)
