"""API baseline evaluation for Experiment 002 — LoRA vs API.

Evaluates three conditions on the test split:
  1. gpt-5.4-mini zero-shot
  2. gpt-5.4-mini few-shot (5 examples from train)
  3. gpt-5.4-nano zero-shot

Usage:
    cd experiments/002-lora-vs-api
    python eval_api.py [--condition all|zero_shot|few_shot|nano] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import polars as pl  # noqa: F401  (imported for downstream tooling parity)
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from prompts import SYSTEM_PROMPT, build_few_shot_prompt, build_prompt

from harness.models import make_openai_client
from harness.runs import record_run
from harness.storage import write_results

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "results" / "runs.db"
RESULTS_PATH = BASE_DIR / "results" / "api_results.parquet"


def load_config() -> dict:
    return yaml.safe_load((BASE_DIR / "config.yaml").read_text())


def load_examples(split_name: str, config: dict) -> list[dict]:
    splits = json.loads((BASE_DIR / "data" / "splits.json").read_text())
    idxs = splits[split_name]
    lines = (BASE_DIR / config["dataset_path"]).read_text().strip().split("\n")
    return [json.loads(lines[i]) for i in idxs]


# ── Scoring ─────────────────────────────────────────────────────────────────


def set_f1(pred_list: list[str], gold_list: list[str]) -> float:
    """Compute F1 between two lists treated as sets (case-insensitive)."""
    pred_set = {s.lower().strip() for s in pred_list}
    gold_set = {s.lower().strip() for s in gold_list}
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    intersection = pred_set & gold_set
    precision = len(intersection) / len(pred_set)
    recall = len(intersection) / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def score_field(field: str, pred_val, gold_val) -> float:
    """Score a single field. Returns 0.0 or 1.0 (or set F1 for lists)."""
    if field == "mentioned_products":
        if not isinstance(pred_val, list):
            pred_val = []
        if not isinstance(gold_val, list):
            gold_val = []
        return set_f1(pred_val, gold_val)
    if field == "customer_name":
        if pred_val is None and gold_val is None:
            return 1.0
        if pred_val is None or gold_val is None:
            return 0.0
        return float(str(pred_val).lower().strip() == str(gold_val).lower().strip())
    if field == "urgency":
        try:
            return float(int(pred_val) == int(gold_val))
        except (TypeError, ValueError):
            return 0.0
    # String enum fields: issue_category, sentiment, primary_request
    return float(str(pred_val).lower().strip() == str(gold_val).lower().strip())


SCHEMA_FIELDS = [
    "customer_name",
    "issue_category",
    "urgency",
    "primary_request",
    "mentioned_products",
    "sentiment",
]


def score_field_f1(pred_ext: dict | None, gold_ext: dict) -> float:
    """Mean field F1 across all 6 fields. Returns 0.0 if pred_ext is None or missing fields."""
    if pred_ext is None:
        return 0.0
    scores = []
    for field in SCHEMA_FIELDS:
        gold_val = gold_ext.get(field)
        pred_val = pred_ext.get(field)
        scores.append(score_field(field, pred_val, gold_val))
    return sum(scores) / len(scores)


def score_strict_all_correct(pred_ext: dict | None, gold_ext: dict) -> float:
    """1.0 only if all 6 fields match exactly."""
    if pred_ext is None:
        return 0.0
    return float(
        all(score_field(f, pred_ext.get(f), gold_ext.get(f)) == 1.0 for f in SCHEMA_FIELDS)
    )


def parse_json_output(text: str) -> dict | None:
    """Attempt to parse JSON from model output. Returns None if parse fails."""
    text = text.strip()
    # Try to extract JSON block if wrapped in markdown
    if "```" in text:
        start = text.find("{", text.find("```"))
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            text = text[start:end]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try finding the first { ... } block
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
    return None


# ── Evaluation ───────────────────────────────────────────────────────────────


def evaluate_condition(
    condition_name: str,
    model: str,
    mode: str,
    n_shots: int,
    test_examples: list[dict],
    train_examples: list[dict],
    config: dict,
    run_id: str,
    limit: int | None = None,
) -> list[dict]:
    """Evaluate one API condition on the test set. Returns list of result rows."""
    generate = make_openai_client(model)

    # Select few-shot examples from train set (fixed seed for reproducibility)
    few_shot_examples: list[dict] = []
    if mode == "few_shot" and n_shots > 0:
        rng = random.Random(0)
        few_shot_examples = rng.sample(train_examples, n_shots)
        logger.info("Few-shot examples (train-set only, seed=0): %d examples selected", n_shots)

    examples = test_examples if limit is None else test_examples[:limit]
    rows = []

    for idx, ex in enumerate(tqdm(examples, desc=condition_name)):
        email = ex["email"]
        gold_ext = ex["extraction"]

        # Build prompt — shared template (D-13)
        if mode == "few_shot":
            user_content = build_few_shot_prompt(email, few_shot_examples)
        else:
            user_content = build_prompt(email)

        # Full prompt with system message (plain-text JSON — D-12)
        full_prompt = f"{SYSTEM_PROMPT}\n\n{user_content}"

        # Time the API call (D-24 latency)
        t0 = time.perf_counter()
        try:
            raw_output = generate(full_prompt, temperature=0)
            latency_sec = time.perf_counter() - t0
            api_error = None
        except Exception as e:
            latency_sec = time.perf_counter() - t0
            raw_output = ""
            api_error = str(e)
            logger.warning("API error on example %d: %s", idx, e)

        # Parse and score
        pred_ext = parse_json_output(raw_output)
        valid_json = pred_ext is not None
        field_f1 = score_field_f1(pred_ext, gold_ext)
        strict_correct = score_strict_all_correct(pred_ext, gold_ext)

        rows.append(
            {
                "run_id": run_id,
                "condition": condition_name,
                "model": model,
                "mode": mode,
                "example_idx": idx,
                "field_f1": field_f1,
                "strict_correct": strict_correct,
                "valid_json": valid_json,
                "latency_sec": latency_sec,
                "raw_output": raw_output,
                "api_error": api_error,
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        type=str,
        default="all",
        help="Condition to run: all, zero_shot, few_shot, nano",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit test examples per condition")
    args = parser.parse_args()

    config = load_config()
    test_examples = load_examples("test", config)
    train_examples = load_examples("train", config)
    logger.info("Test examples: %d, Train examples: %d", len(test_examples), len(train_examples))

    DB_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.parent.mkdir(exist_ok=True)

    # Condition definitions from config (D-11)
    conditions = [
        {
            "name": "gpt-5.4-mini_zero_shot",
            "model": "gpt-5.4-mini",
            "mode": "zero_shot",
            "n_shots": 0,
        },
        {
            "name": "gpt-5.4-mini_few_shot_5",
            "model": "gpt-5.4-mini",
            "mode": "few_shot",
            "n_shots": 5,
        },
        {
            "name": "gpt-5.4-nano_zero_shot",
            "model": "gpt-5.4-nano",
            "mode": "zero_shot",
            "n_shots": 0,
        },
    ]

    # Filter by --condition flag
    if args.condition != "all":
        conditions = [c for c in conditions if args.condition in c["name"]]
        if not conditions:
            raise ValueError(
                f"Unknown condition: {args.condition}. Valid: all, zero_shot, few_shot, nano"
            )

    for cond in conditions:
        logger.info("=== Evaluating condition: %s ===", cond["name"])
        run_config = {
            "model": cond["model"],
            "mode": cond["mode"],
            "n_shots": cond["n_shots"],
            "condition": cond["name"],
            "temperature": 0,
            "n_test_examples": len(test_examples),
            "seed": 0,
        }

        # Use harness.runs.record_run for each API condition (D-20)
        with record_run(
            experiment_id="002-lora-vs-api",
            config=run_config,
            db_path=DB_PATH,
            notes=f"API baseline eval: {cond['name']}",
        ) as run_id:
            rows = evaluate_condition(
                condition_name=cond["name"],
                model=cond["model"],
                mode=cond["mode"],
                n_shots=cond["n_shots"],
                test_examples=test_examples,
                train_examples=train_examples,
                config=config,
                run_id=run_id,
                limit=args.limit,
            )

        # Write results to parquet (append)
        write_results(RESULTS_PATH, rows)
        n = len(rows)
        valid_json_rate = sum(r["valid_json"] for r in rows) / n if n > 0 else 0.0
        mean_f1 = sum(r["field_f1"] for r in rows) / n if n > 0 else 0.0
        logger.info(
            "Condition %s: n=%d, mean_field_f1=%.4f, valid_json_rate=%.4f",
            cond["name"],
            n,
            mean_f1,
            valid_json_rate,
        )

    logger.info("All conditions complete. Results at: %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
