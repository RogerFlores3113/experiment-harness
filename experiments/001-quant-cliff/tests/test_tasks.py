"""Scorer unit tests for Experiment 001 — Quantization Cliff.

These tests run without a model. Imports scorer implementations from
the task modules in tasks/*.py (Wave 2 implementations must match the
contracts inlined in the original Plan 01 scaffold).
"""

import json
import sys
from pathlib import Path

import pytest

# Make tasks/ importable when running from repo root via pytest
sys.path.insert(0, str(Path(__file__).parent.parent))

from tasks.extraction import load_extraction, score_extraction, score_extraction_strict
from tasks.gsm8k import score_gsm8k
from tasks.triviaqa import normalize_answer, score_triviaqa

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


def test_extraction_scorer_three_fields_match():
    pred = {
        "customer_name": "Alice",
        "issue_category": "billing",
        "urgency": 3,
        "requested_action": "wrong",
    }
    assert score_extraction(json.dumps(pred), _GOLD_FULL) == 0.75


def test_extraction_strict_perfect():
    assert score_extraction_strict(json.dumps(_GOLD_FULL), _GOLD_FULL) == 1.0


def test_extraction_strict_partial():
    pred = {
        "customer_name": "Alice",
        "issue_category": "billing",
        "urgency": 3,
        "requested_action": "wrong",
    }
    assert score_extraction_strict(json.dumps(pred), _GOLD_FULL) == 0.0


def test_load_extraction_missing_file():
    with pytest.raises(FileNotFoundError) as exc_info:
        load_extraction(Path("nonexistent_path.jsonl"))
    assert "generate_extraction.py" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Prompt format tests (import from prompts.py)
# ---------------------------------------------------------------------------


def _load_prompts():
    """Load prompts module without requiring package installation."""
    import importlib.util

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
