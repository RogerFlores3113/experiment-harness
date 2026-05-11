"""LoRA fine-tuning pipeline for Experiment 002 — LoRA vs API.

Usage (single run):
    cd experiments/002-lora-vs-api
    python train.py [--config config.yaml] [--sanity] [--r 16] [--lr 2e-4] [--seed 0]

Programmatic use (for sweep in sweep.py):
    from train import run_training
    run_training({"lora.r": 8, "training.lr": 1e-4, "training.seed": 1})

Design notes:
- Completion-only loss is enabled (PROJECT-EXP2.md Part 12 critical pitfall) — loss
  is computed only on assistant-turn tokens, not on the user-turn prompt.
- The shared run-recording helper is intentionally NOT used here (D-21). Training is
  not an inference eval; results are written to a custom JSONL log instead.
- Per-step metrics are written to results/training_log.jsonl. No cloud trackers.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent


def load_config(config_path: Path = BASE_DIR / "config.yaml") -> dict:
    return yaml.safe_load(config_path.read_text())


def apply_overrides(config: dict, overrides: dict[str, Any]) -> dict:
    """Apply dot-notation overrides, e.g. {'lora.r': 8} sets config['lora']['r'] = 8."""
    cfg = copy.deepcopy(config)
    for key, value in overrides.items():
        parts = key.split(".")
        obj = cfg
        for part in parts[:-1]:
            obj = obj[part]
        obj[parts[-1]] = value
    return cfg


def load_examples(split_name: str, config: dict) -> list[dict]:
    """Load examples for a split using the index list in data/splits.json."""
    splits = json.loads((BASE_DIR / "data" / "splits.json").read_text())
    idxs = splits[split_name]
    lines = (BASE_DIR / config["dataset_path"]).read_text().strip().split("\n")
    return [json.loads(lines[i]) for i in idxs]


def _import_prompts():
    """Lazy-import the sibling prompts module by file path (no cwd dependency)."""
    sys.path.insert(0, str(BASE_DIR))
    import prompts  # type: ignore[import-not-found]

    return prompts


def format_example(example: dict, tokenizer: AutoTokenizer) -> str:
    """Format a training example as a chat string using the model's chat template.

    The assistant turn contains the JSON extraction — this is what the model learns.
    User turn contains the extraction prompt — loss is masked out by
    completion_only_loss=True so the model is not trained to reproduce the prompt.
    """
    prompts = _import_prompts()
    user_content = prompts.build_prompt(example["email"])
    assistant_content = json.dumps(example["extraction"], ensure_ascii=False)
    messages = [
        {"role": "system", "content": prompts.SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def make_hf_dataset(examples: list[dict], tokenizer: AutoTokenizer) -> Dataset:
    """Create a HuggingFace Dataset with a 'text' column formatted for SFT."""
    formatted = [format_example(ex, tokenizer) for ex in examples]
    return Dataset.from_dict({"text": formatted})


def capture_run_metadata(config: dict, run_name: str) -> dict:
    """Capture git SHA, hardware fingerprint, and config for logging (BEHAVIOR.MD)."""
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=str(BASE_DIR)
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, cwd=str(BASE_DIR)
        ).strip()
        git_dirty = bool(dirty)
    except Exception:
        git_sha = "unknown"
        git_dirty = False

    try:
        hw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
    except Exception:
        hw = "unknown"

    return {
        "run_name": run_name,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "hardware": hw,
        "config": config,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _build_lora_config(lora_cfg: dict) -> LoraConfig:
    return LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
    )


def _load_model_and_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # required for causal LM training
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda"
    )
    model.enable_input_require_grads()
    return model, tokenizer


def run_training(config_overrides: dict[str, Any] | None = None) -> dict:
    """Train the LoRA adapter and return result metadata.

    Args:
        config_overrides: Dot-notation overrides, e.g.
            {"lora.r": 8, "training.lr": 1e-4, "training.seed": 1}

    Returns:
        Dict with keys: run_name, output_dir, val_loss, metadata.
    """
    config = load_config()
    if config_overrides:
        config = apply_overrides(config, config_overrides)

    lora_cfg = config["lora"]
    train_cfg = config["training"]

    r = lora_cfg["r"]
    lr = train_cfg["lr"]
    seed = train_cfg.get("seed", 0)
    run_name = f"qwen-1.5b-r{r}-lr{lr:.0e}-s{seed}"
    output_dir = BASE_DIR / "runs" / run_name

    logger.info("Starting training run: %s", run_name)
    meta = capture_run_metadata(config, run_name)

    model_name = config["base_model"]
    model, tokenizer = _load_model_and_tokenizer(model_name)
    logger.info("Loaded base model: %s", model_name)

    lora_config = _build_lora_config(lora_cfg)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_examples = load_examples("train", config)
    val_examples = load_examples("val", config)
    logger.info("Dataset: %d train, %d val", len(train_examples), len(val_examples))

    train_dataset = make_hf_dataset(train_examples, tokenizer)
    val_dataset = make_hf_dataset(val_examples, tokenizer)

    results_dir = BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    log_file = results_dir / "training_log.jsonl"

    # CRITICAL: completion_only_loss=True (Part 12) — loss only on assistant tokens.
    sft_config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["per_device_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["lr"],
        lr_scheduler_type=train_cfg["scheduler"],
        warmup_ratio=train_cfg["warmup_ratio"],
        bf16=train_cfg["bf16"],
        optim="adamw_torch",
        logging_steps=train_cfg.get("logging_steps", 20),
        eval_strategy=train_cfg.get("eval_strategy", "steps"),
        eval_steps=train_cfg.get("eval_steps", 50),
        save_strategy=train_cfg.get("save_strategy", "steps"),
        save_steps=train_cfg.get("save_steps", 200),
        save_total_limit=train_cfg.get("save_total_limit", 3),
        load_best_model_at_end=train_cfg.get("load_best_model_at_end", True),
        metric_for_best_model=train_cfg.get("metric_for_best_model", "eval_loss"),
        seed=seed,
        report_to="none",  # no cloud trackers (CLAUDE.md / BEHAVIOR.MD)
        completion_only_loss=True,  # CRITICAL — see Part 12
        dataset_text_field="text",
    )

    class LogToFileCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                entry = {"step": state.global_step, "run_name": run_name, **logs}
                with log_file.open("a") as f:
                    f.write(json.dumps(entry) + "\n")

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        callbacks=[LogToFileCallback()],
    )

    train_result = trainer.train()
    meta["train_result"] = train_result.metrics
    meta["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    try:
        meta["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        meta["peak_vram_gb"] = None

    logger.info("Training complete. Best checkpoint at: %s", output_dir)

    eval_result = trainer.evaluate()
    val_loss = eval_result.get("eval_loss", float("nan"))
    meta["val_loss"] = val_loss
    logger.info("Val loss: %.4f", val_loss)

    run_meta_path = output_dir / "run_metadata.json"
    run_meta_path.parent.mkdir(parents=True, exist_ok=True)
    run_meta_path.write_text(json.dumps(meta, indent=2, default=str))

    return {
        "run_name": run_name,
        "output_dir": str(output_dir),
        "val_loss": val_loss,
        "metadata": meta,
    }


def run_sanity_check(config: dict) -> None:
    """Run 100 steps on a 200-example subset to verify loss decreases and JSON generates.

    Implements kill criterion K-01: if loss does not decrease after 100 steps,
    abort with RuntimeError so the calling shell sees a non-zero exit.
    """
    logger.info("=== SANITY CHECK: 100 steps ===")

    lora_cfg = config["lora"]
    train_cfg = config["training"]

    model_name = config["base_model"]
    model, tokenizer = _load_model_and_tokenizer(model_name)

    model = get_peft_model(model, _build_lora_config(lora_cfg))

    train_examples = load_examples("train", config)
    train_dataset = make_hf_dataset(train_examples[:200], tokenizer)

    output_dir = BASE_DIR / "runs" / "sanity"
    sft_config = SFTConfig(
        output_dir=str(output_dir),
        max_steps=100,
        per_device_train_batch_size=train_cfg["per_device_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["lr"],
        bf16=train_cfg["bf16"],
        logging_steps=10,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        completion_only_loss=True,  # CRITICAL
        dataset_text_field="text",
        seed=train_cfg.get("seed", 0),
    )

    loss_log: list[tuple[int, float]] = []

    class CaptureCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                loss_log.append((state.global_step, float(logs["loss"])))
                logger.info("Step %d: loss=%.4f", state.global_step, logs["loss"])

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        callbacks=[CaptureCallback()],
    )
    trainer.train()

    if len(loss_log) >= 2:
        first_loss = loss_log[0][1]
        last_loss = loss_log[-1][1]
        decreased = last_loss < first_loss
        logger.info("Loss: %.4f -> %.4f (decreased: %s)", first_loss, last_loss, decreased)
    else:
        first_loss = loss_log[0][1] if loss_log else None
        last_loss = loss_log[-1][1] if loss_log else None
        decreased = False
        logger.warning("Not enough loss logs to check decrease")

    # Generate a sample to verify the model can still produce text.
    model.eval()
    prompts = _import_prompts()
    test_email = "Hi, I need to cancel my subscription. Name: Test User."
    user_content = prompts.build_prompt(test_email)
    messages = [
        {"role": "system", "content": prompts.SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    new_ids = out[0][inputs["input_ids"].shape[1] :]
    generation = tokenizer.decode(new_ids, skip_special_tokens=True)
    logger.info("Sample generation:\n%s", generation)

    try:
        json.loads(generation.strip())
        json_valid = True
    except json.JSONDecodeError:
        json_valid = False
    logger.info("JSON valid: %s", json_valid)

    sanity_results = {
        "loss_log": loss_log,
        "loss_decreased": decreased,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "sample_generation": generation,
        "sample_json_valid": json_valid,
    }
    results_dir = BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "sanity_run.json").write_text(json.dumps(sanity_results, indent=2))

    if not decreased:
        logger.error("KILL CRITERION K-01: loss did not decrease after sanity run.")
        raise RuntimeError("Sanity run failed: loss did not decrease")

    logger.info("=== SANITY CHECK PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(BASE_DIR / "config.yaml"))
    parser.add_argument("--sanity", action="store_true", help="Run 100-step sanity check only")
    parser.add_argument("--r", type=int, default=None, help="LoRA rank override")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override")
    parser.add_argument("--seed", type=int, default=None, help="Training seed override")
    args = parser.parse_args()

    config = load_config(Path(args.config))

    if args.sanity:
        run_sanity_check(config)
        return

    overrides: dict[str, Any] = {}
    if args.r is not None:
        overrides["lora.r"] = args.r
    if args.lr is not None:
        overrides["training.lr"] = args.lr
    if args.seed is not None:
        overrides["training.seed"] = args.seed

    result = run_training(overrides if overrides else None)
    logger.info("Training complete: %s | val_loss=%.4f", result["run_name"], result["val_loss"])


if __name__ == "__main__":
    main()
