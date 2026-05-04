"""Scorer unit tests for Experiment 001 — Quantization Cliff.

These tests run without a model. Scorer implementations are inlined here as
the contract that tasks/*.py modules must match when implemented in Wave 2.
"""

import json
import re
import string

import pytest


# ---------------------------------------------------------------------------
# Scorer implementations (inlined contract — Wave 2 task modules must match)
# ---------------------------------------------------------------------------


def score_gsm8k(output: str, gold: str) -> float:
    """Extract last number from output, compare to gold. Exact match."""
    numbers = re.findall(r"-?[\d,]+(?:\.\d+)?", output.replace(",", ""))
    pred = numbers[-1] if numbers else ""
    return float(pred == gold)


def normalize_answer(s: str) -> str:
    """Standard TriviaQA normalization: lowercase, strip punct, strip articles."""
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def score_triviaqa(output: str, gold: str, aliases: list) -> float:
    """Normalized exact match against gold or any alias."""
    pred = normalize_answer(output.strip())
    return float(
        pred == normalize_answer(gold)
        or any(pred == normalize_answer(a) for a in aliases)
    )


def score_extraction(output: str, gold: dict) -> float:
    """Field-wise accuracy averaged over 4 fields. Returns 0.0 on JSON parse failure."""
    try:
        pred = json.loads(output.strip())
    except json.JSONDecodeError:
        return 0.0
    fields = ["customer_name", "issue_category", "urgency", "requested_action"]
    scores = [
        float(
            str(pred.get(f, "")).strip().lower() == str(gold.get(f, "")).strip().lower()
        )
        for f in fields
    ]
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# GSM8K scorer tests
# ---------------------------------------------------------------------------


def test_gsm8k_scorer_with_hash_marker():
    assert score_gsm8k("...#### 42", "42") == 1.0


def test_gsm8k_scorer_last_number_match():
    assert score_gsm8k("The answer is 100", "100") == 1.0


def test_gsm8k_scorer_wrong_answer():
    assert score_gsm8k("I think it is 5", "42") == 0.0


def test_gsm8k_scorer_empty_output():
    assert score_gsm8k("", "42") == 0.0


# ---------------------------------------------------------------------------
# TriviaQA normalization tests
# ---------------------------------------------------------------------------


def test_normalize_drops_article_the():
    assert normalize_answer("The Beatles") == "beatles"


def test_normalize_drops_article_a():
    assert normalize_answer("A Cat") == "cat"


def test_normalize_strips_punctuation():
    assert normalize_answer("Hello, World!") == "hello world"


# ---------------------------------------------------------------------------
# TriviaQA scorer tests
# ---------------------------------------------------------------------------


def test_triviaqa_scorer_match_via_aliases():
    assert score_triviaqa("beatles", "The Beatles", ["the beatles", "beatles"]) == 1.0


def test_triviaqa_scorer_wrong_answer():
    assert score_triviaqa("wrong", "The Beatles", ["the beatles"]) == 0.0


# ---------------------------------------------------------------------------
# Extraction scorer tests
# ---------------------------------------------------------------------------


_GOLD_FULL = {
    "customer_name": "Alice",
    "issue_category": "billing",
    "urgency": 3,
    "requested_action": "refund",
}

_GOLD_ONE_WRONG = {
    "customer_name": "Alice",
    "issue_category": "billing",
    "urgency": 3,
    "requested_action": "refund",
}


def test_extraction_scorer_perfect_match():
    output = json.dumps(_GOLD_FULL)
    assert score_extraction(output, _GOLD_FULL) == 1.0


def test_extraction_scorer_invalid_json():
    assert score_extraction("invalid json", _GOLD_FULL) == 0.0


def test_extraction_scorer_one_field_wrong():
    pred = {
        "customer_name": "Alice",
        "issue_category": "billing",
        "urgency": 3,
        "requested_action": "wrong",
    }
    assert score_extraction(json.dumps(pred), _GOLD_ONE_WRONG) == 0.75


# ---------------------------------------------------------------------------
# Prompt format tests (import from prompts.py)
# ---------------------------------------------------------------------------


def _load_prompts():
    """Load prompts module without requiring package installation."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "prompts",
        Path(__file__).parent.parent / "prompts.py",
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture(scope="module")
def prompts():
    return _load_prompts()


def test_gsm8k_prompt_contains_im_start(prompts):
    p = prompts.format_gsm8k_prompt("2+2=?")
    assert "<|im_start|>system" in p


def test_gsm8k_prompt_contains_im_end(prompts):
    p = prompts.format_gsm8k_prompt("2+2=?")
    assert "<|im_end|>" in p


def test_gsm8k_prompt_ends_with_assistant_header(prompts):
    p = prompts.format_gsm8k_prompt("2+2=?")
    assert p.endswith("<|im_start|>assistant\n")
