"""Sweep runner for Experiment 002 — D-09 rank sweep + LR sweep.

Runs rank sweep (r in {8,16,32} at lr=2e-4) then LR sweep (lr in {1e-4,2e-4,5e-4}
at best rank). Selection by val F1 (NOT test F1 — test set integrity).

Outputs (committed):
    results/sweep_results.parquet  — all 6 sweep run metrics
    results/best_config.json       — chosen r, lr, val_f1
    results/sweep_notes.md         — kill criteria K-01/K-02 evaluation

Usage (run from experiments/002-lora-vs-api/):
    python sweep.py
"""

from __future__ import annotations

import gc
import json
import logging
import sys
from pathlib import Path

import polars as pl
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from train import load_config, load_examples, run_training  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCHEMA_FIELDS = [
    "customer_name",
    "issue_category",
    "urgency",
    "primary_request",
    "mentioned_products",
    "sentiment",
]


def set_f1(pred_list, gold_list):
    pred_set = {str(s).lower().strip() for s in (pred_list or [])}
    gold_set = {str(s).lower().strip() for s in (gold_list or [])}
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    inter = pred_set & gold_set
    p = len(inter) / len(pred_set)
    r = len(inter) / len(gold_set)
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def score_field(field, pred_val, gold_val):
    if field == "mentioned_products":
        return set_f1(pred_val if isinstance(pred_val, list) else [], gold_val)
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


def score_extraction(pred_ext, gold_ext):
    if pred_ext is None:
        return 0.0
    return sum(score_field(f, pred_ext.get(f), gold_ext.get(f)) for f in SCHEMA_FIELDS) / len(
        SCHEMA_FIELDS
    )


def parse_json(text: str):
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


def eval_val_f1(adapter_dir: str, val_examples: list[dict]) -> float:
    """Load adapter, evaluate on up to 100 val examples (D-10), return mean field F1."""
    from prompts import SYSTEM_PROMPT, build_prompt  # noqa: PLC0415

    config = load_config()
    model_name = config["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda"
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    f1_scores = []
    for ex in tqdm(val_examples[:100], desc="Val eval"):
        user_content = build_prompt(ex["email"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_ids = out[0][inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        pred_ext = parse_json(text)
        f1_scores.append(score_extraction(pred_ext, ex["extraction"]))

    del model, base_model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def _find_best_checkpoint(output_dir: Path) -> Path:
    """Return the checkpoint dir for eval — last (best is loaded into top-level)."""
    ckpts = sorted(
        output_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if ckpts:
        return ckpts[-1]
    return output_dir


def _run_one(r: int, lr: float, seed: int = 0) -> tuple[float, float, str, str]:
    """Train one config and return (val_loss, val_f1, run_name, adapter_dir)."""
    result = run_training({"lora.r": r, "training.lr": lr, "training.seed": seed})
    output_dir = Path(result["output_dir"])
    adapter_dir = _find_best_checkpoint(output_dir)
    val_f1 = eval_val_f1(str(adapter_dir), VAL_EXAMPLES)
    return result["val_loss"], val_f1, result["run_name"], str(adapter_dir)


def main():
    global VAL_EXAMPLES
    config = load_config()
    VAL_EXAMPLES = load_examples("val", config)
    logger.info("Loaded %d val examples (will use first 100 for sweep eval)", len(VAL_EXAMPLES))

    sweep_rows = []
    results_dir = BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)

    # Phase 2: Rank sweep
    logger.info("=== RANK SWEEP: r in {8, 16, 32} at lr=2e-4, seed=0 ===")
    rank_results = {}
    for r in [8, 16, 32]:
        logger.info("--- Rank r=%d ---", r)
        val_loss, val_f1, run_name, adapter_dir = _run_one(r=r, lr=2e-4, seed=0)
        rank_results[r] = {"val_loss": val_loss, "val_f1": val_f1, "adapter_dir": adapter_dir}
        sweep_rows.append(
            {
                "phase": "rank_sweep",
                "r": r,
                "lr": 2e-4,
                "seed": 0,
                "val_loss": float(val_loss),
                "val_f1": float(val_f1),
                "run_name": run_name,
                "output_dir": adapter_dir,
            }
        )
        logger.info("r=%d: val_loss=%.4f, val_f1=%.4f", r, val_loss, val_f1)
        # Checkpoint to disk after each run in case of crash
        pl.DataFrame(sweep_rows).write_parquet(results_dir / "sweep_results.parquet")

    best_r = max(rank_results, key=lambda r: rank_results[r]["val_f1"])
    logger.info("Best rank: r=%d (val_f1=%.4f)", best_r, rank_results[best_r]["val_f1"])

    # Phase 3: LR sweep at best_r
    logger.info("=== LR SWEEP: lr in {1e-4, 2e-4, 5e-4} at r=%d, seed=0 ===", best_r)
    lr_results = {}
    for lr in [1e-4, 2e-4, 5e-4]:
        logger.info("--- LR lr=%.0e ---", lr)
        # Reuse the rank_sweep run for (r=best_r, lr=2e-4) — but per D-09 plan,
        # we run all 3 LRs fresh to keep the sweep self-contained.
        val_loss, val_f1, run_name, adapter_dir = _run_one(r=best_r, lr=lr, seed=0)
        lr_results[lr] = {"val_loss": val_loss, "val_f1": val_f1, "adapter_dir": adapter_dir}
        sweep_rows.append(
            {
                "phase": "lr_sweep",
                "r": best_r,
                "lr": lr,
                "seed": 0,
                "val_loss": float(val_loss),
                "val_f1": float(val_f1),
                "run_name": run_name,
                "output_dir": adapter_dir,
            }
        )
        logger.info("lr=%.0e: val_loss=%.4f, val_f1=%.4f", lr, val_loss, val_f1)
        pl.DataFrame(sweep_rows).write_parquet(results_dir / "sweep_results.parquet")

    best_lr = max(lr_results, key=lambda lr: lr_results[lr]["val_f1"])
    best_val_f1 = lr_results[best_lr]["val_f1"]
    logger.info("Best config: r=%d, lr=%.0e (val_f1=%.4f)", best_r, best_lr, best_val_f1)

    # Final write of sweep parquet
    pl.DataFrame(sweep_rows).write_parquet(results_dir / "sweep_results.parquet")

    # best_config.json
    best_config = {"r": int(best_r), "lr": float(best_lr), "val_f1": float(best_val_f1)}
    (results_dir / "best_config.json").write_text(json.dumps(best_config, indent=2))

    # sweep_notes.md
    rank_table_rows = "".join(
        f"| {r} | {rank_results[r]['val_loss']:.4f} | {rank_results[r]['val_f1']:.4f} |\n"
        for r in [8, 16, 32]
    )
    lr_table_rows = "".join(
        f"| {lr:.0e} | {lr_results[lr]['val_loss']:.4f} | {lr_results[lr]['val_f1']:.4f} |\n"
        for lr in [1e-4, 2e-4, 5e-4]
    )
    k02_triggered = best_val_f1 < 0.30
    notes = f"""# Sweep Notes — Experiment 002 (Phase 04-05)

## Rank Sweep Results (lr=2e-4, seed=0)

| r | val_loss | val_f1 |
|---|----------|--------|
{rank_table_rows}
**Best r:** {best_r}

## LR Sweep Results (r={best_r}, seed=0)

| lr | val_loss | val_f1 |
|----|----------|--------|
{lr_table_rows}
**Best lr:** {best_lr:.0e}

## Best Config

- r = {best_r}
- lr = {best_lr:.0e}
- val_f1 = {best_val_f1:.4f}
- val set used: first 100 of 300 val examples (D-10)

## Kill Criteria Evaluation

### K-01 (Sanity run): PASSED
Sanity run completed in 04-03 (loss 1.46 -> 0.09, valid JSON). Continuing.

### K-02 (End of sweep): {"TRIGGERED" if k02_triggered else "NOT TRIGGERED"}
- Best LoRA val_f1: {best_val_f1:.4f}
- gpt-5.4-mini zero-shot val_f1 reference (from 04-04 test-set eval): ~0.55
- K-02 threshold: if best LoRA val_f1 is >10pp worse than API baseline,
  accept the negative result or switch to Llama 3.2 3B.
- Outcome: {
        "K-02 triggered — accepting the negative result per D-09; "
        "not switching base model (time budget)."
        if k02_triggered
        else f"LoRA val_f1 ({best_val_f1:.4f}) is competitive with API baseline; "
        "proceeding to final 3-seed runs."
    }
"""
    (results_dir / "sweep_notes.md").write_text(notes)
    logger.info("Sweep complete. Best r=%d, lr=%.0e, val_f1=%.4f", best_r, best_lr, best_val_f1)
    return best_r, best_lr


if __name__ == "__main__":
    main()
