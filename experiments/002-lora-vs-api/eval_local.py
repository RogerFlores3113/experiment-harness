"""Local LoRA adapter evaluation for Experiment 002 — LoRA vs API.

Evaluates all 3 final adapters (adapters/seed_0, seed_1, seed_2) on the test set.
Records per-sample field_f1, strict_correct, valid_json, and latency_sec.

Usage:
    cd experiments/002-lora-vs-api
    python eval_local.py [--adapter adapters/seed_0] [--limit N]
    python eval_local.py --all  # evaluates all 3 seeds
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import polars as pl
import torch
import yaml
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
RESULTS_PATH = BASE_DIR / "results" / "lora_results.parquet"

# ── Schema / scoring (duplicated from eval_api.py — build-to-delete principle) ──

SCHEMA_FIELDS = [
    "customer_name",
    "issue_category",
    "urgency",
    "primary_request",
    "mentioned_products",
    "sentiment",
]


def set_f1(pred_list, gold_list):
    pred_set = {str(s).lower().strip() for s in (pred_list if isinstance(pred_list, list) else [])}
    gold_set = {str(s).lower().strip() for s in (gold_list if isinstance(gold_list, list) else [])}
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    inter = pred_set & gold_set
    p, r = len(inter) / len(pred_set), len(inter) / len(gold_set)
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def score_field(field, pred_val, gold_val):
    if field == "mentioned_products":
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
        except Exception:
            return 0.0
    return float(str(pred_val).lower().strip() == str(gold_val).lower().strip())


def score_field_f1(pred_ext, gold_ext):
    if pred_ext is None:
        return 0.0
    return sum(score_field(f, pred_ext.get(f), gold_ext.get(f)) for f in SCHEMA_FIELDS) / len(
        SCHEMA_FIELDS
    )


def score_strict_all_correct(pred_ext, gold_ext):
    if pred_ext is None:
        return 0.0
    return float(
        all(score_field(f, pred_ext.get(f), gold_ext.get(f)) == 1.0 for f in SCHEMA_FIELDS)
    )


def parse_json_output(text):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end])
            except Exception:
                pass
    return None


# ── Evaluation ──────────────────────────────────────────────────────────────


def load_examples(split_name: str, config: dict) -> list[dict]:
    splits = json.loads((BASE_DIR / "data" / "splits.json").read_text())
    idxs = splits[split_name]
    lines = (BASE_DIR / config["dataset_path"]).read_text().strip().split("\n")
    return [json.loads(lines[i]) for i in idxs]


def evaluate_adapter(
    adapter_path: str,
    seed: int,
    test_examples: list[dict],
    config: dict,
    limit: int | None = None,
) -> list[dict]:
    """Evaluate a LoRA adapter on the test set. Returns list of result rows."""
    sys.path.insert(0, str(BASE_DIR))
    from prompts import SYSTEM_PROMPT, build_prompt

    model_name = config["base_model"]
    logger.info("Loading base model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    logger.info("Loading adapter from: %s", adapter_path)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    examples = test_examples if limit is None else test_examples[:limit]
    rows = []

    for idx, ex in enumerate(tqdm(examples, desc=f"seed_{seed}")):
        user_content = build_prompt(ex["email"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        t0 = time.perf_counter()
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        new_ids = out[0][inputs["input_ids"].shape[1] :]
        raw_output = tokenizer.decode(new_ids, skip_special_tokens=True)
        latency_sec = time.perf_counter() - t0

        pred_ext = parse_json_output(raw_output)
        valid_json = pred_ext is not None
        field_f1 = score_field_f1(pred_ext, ex["extraction"])
        strict_correct = score_strict_all_correct(pred_ext, ex["extraction"])

        rows.append(
            {
                "condition": "lora",
                "seed": seed,
                "adapter_path": adapter_path,
                "example_idx": idx,
                "field_f1": field_f1,
                "strict_correct": strict_correct,
                "valid_json": valid_json,
                "latency_sec": latency_sec,
                "raw_output": raw_output,
            }
        )

    del model, base_model
    torch.cuda.empty_cache()

    mean_f1 = sum(r["field_f1"] for r in rows) / len(rows) if rows else 0.0
    valid_json_rate = sum(r["valid_json"] for r in rows) / len(rows) if rows else 0.0
    logger.info(
        "Adapter seed_%d: n=%d, mean_field_f1=%.4f, valid_json_rate=%.4f",
        seed,
        len(rows),
        mean_f1,
        valid_json_rate,
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=str, default=None, help="Path to a single adapter")
    parser.add_argument("--all", action="store_true", help="Evaluate all 3 seed adapters")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = yaml.safe_load((BASE_DIR / "config.yaml").read_text())
    test_examples = load_examples("test", config)
    logger.info("Test set: %d examples", len(test_examples))
    RESULTS_PATH.parent.mkdir(exist_ok=True)

    if args.all or args.adapter is None:
        adapters = [(i, str(BASE_DIR / "adapters" / f"seed_{i}")) for i in [0, 1, 2]]
    else:
        seed = int(Path(args.adapter).name.split("_")[-1]) if "seed_" in args.adapter else 0
        adapters = [(seed, args.adapter)]

    all_rows = []
    for seed, adapter_path in adapters:
        rows = evaluate_adapter(adapter_path, seed, test_examples, config, limit=args.limit)
        all_rows.extend(rows)

    if RESULTS_PATH.exists():
        existing = pl.read_parquet(RESULTS_PATH)
        pl.concat([existing, pl.DataFrame(all_rows)]).write_parquet(RESULTS_PATH)
    else:
        pl.DataFrame(all_rows).write_parquet(RESULTS_PATH)

    logger.info("LoRA results saved to %s (%d total rows)", RESULTS_PATH, len(all_rows))


if __name__ == "__main__":
    main()
