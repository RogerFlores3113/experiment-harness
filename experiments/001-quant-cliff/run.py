"""Experiment 001 — Quantization Cliff: main runner.

Loop order: seed -> quant -> task (D-03)
- Loads each GGUF once per (seed, quant) and runs all 3 tasks before unloading
- Checks resumability before each (seed, quant, task) triple via SQLite (D-06)
- Prints per-sample progress to stdout (D-07)
- Calls write_results once per task run, never per sample (Pitfall 4)
- Per-run config hash includes _active_quant, _active_task, _seed (Pitfall 3)
"""

from __future__ import annotations

import gc
import logging
import sqlite3
import sys
import time
from pathlib import Path

# Make harness/ (repo root) and tasks/ (this dir) importable regardless of CWD.
# Repo root must be on sys.path BEFORE the harness imports below.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from harness.config import hash_config, load_config, validate_config  # noqa: E402
from harness.models import make_llama_cpp_client  # noqa: E402
from harness.runs import record_run  # noqa: E402
from harness.storage import write_results  # noqa: E402

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Resumability helper (inline — no harness helper exists, see D-06 + Pattern 3)
# ---------------------------------------------------------------------------


def run_is_complete(db_path: Path, config_hash: str, task_name: str) -> bool:
    """Return True if a run with this config_hash and task_name already completed.

    Queries SQLite for a row where config_hash matches and notes equals task_name
    and ended_at IS NOT NULL. The notes field is set to task_name in record_run so
    this query stays simple (research Pattern 3 alternative).
    """
    if not db_path.exists():
        return False
    conn = sqlite3.connect(str(db_path))
    sql = (
        "SELECT run_id FROM runs"
        " WHERE config_hash = ? AND notes = ? AND ended_at IS NOT NULL LIMIT 1"
    )
    row = conn.execute(sql, (config_hash, task_name)).fetchone()
    conn.close()
    return row is not None


# ---------------------------------------------------------------------------
# Task dispatcher
# ---------------------------------------------------------------------------


def load_task(task_name: str, seed: int, n: int, extraction_path: Path) -> list[dict]:
    """Load samples for the given task. Returns list of sample dicts with 'prompt'."""
    if task_name == "gsm8k":
        from tasks.gsm8k import load_gsm8k

        return load_gsm8k(seed=seed, n=n)
    elif task_name == "triviaqa":
        from tasks.triviaqa import load_triviaqa

        return load_triviaqa(seed=seed, n=n)
    elif task_name == "extraction":
        from tasks.extraction import load_extraction

        return load_extraction(path=extraction_path)
    else:
        raise ValueError(f"Unknown task: {task_name}")


def score_sample(task_name: str, output: str, sample: dict) -> float:
    """Score a single model output against the gold answer."""
    if task_name == "gsm8k":
        from tasks.gsm8k import score_gsm8k

        return score_gsm8k(output=output, gold=sample["gold"])
    elif task_name == "triviaqa":
        from tasks.triviaqa import score_triviaqa

        return score_triviaqa(output=output, gold=sample["gold"], aliases=sample["aliases"])
    elif task_name == "extraction":
        from tasks.extraction import score_extraction

        return score_extraction(output=output, gold=sample["gold"])
    else:
        raise ValueError(f"Unknown task: {task_name}")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main() -> None:
    """Execute the full seed -> quant -> task inference loop."""
    repo_root = Path(__file__).parent.parent.parent  # run.py is in experiments/001-quant-cliff/
    config_path = Path(__file__).parent / "config.yaml"
    base_config = load_config(config_path)
    validate_config(
        base_config,
        ["quants", "tasks", "seeds", "inference", "data", "db_path", "parquet_path"],
    )

    db_path = repo_root / base_config["db_path"]
    parquet_path = repo_root / base_config["parquet_path"]
    extraction_path = repo_root / base_config["data"]["extraction_path"]

    db_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    for seed in base_config["seeds"]:
        for quant in base_config["quants"]:
            model_path = repo_root / base_config["models_dir"] / quant["file"]
            if not model_path.exists():
                logger.warning("GGUF not found, skipping: %s", model_path)
                continue

            # Load GGUF once per (seed, quant) — reused for all 3 tasks (D-03)
            logger.info("Loading %s (seed=%d)", quant["name"], seed)
            client = make_llama_cpp_client(
                model_path=model_path,
                n_gpu_layers=base_config["inference"]["n_gpu_layers"],
                context_length=base_config["inference"]["context_length"],
                seed=seed,
            )

            for task in base_config["tasks"]:
                # Per-run config for unique hash per (seed, quant, task) — D-06 + Pitfall 3
                per_run_config = {
                    **base_config,
                    "model": quant["file"],
                    "_active_quant": quant["name"],
                    "_active_task": task["name"],
                    "_seed": seed,
                }
                config_hash = hash_config(per_run_config)

                # Resumability check before running (D-06)
                if run_is_complete(db_path, config_hash, task["name"]):
                    logger.info(
                        "SKIP [seed=%d quant=%s task=%s] already complete",
                        seed,
                        quant["name"],
                        task["name"],
                    )
                    continue

                logger.info(
                    "START [seed=%d quant=%s task=%s]",
                    seed,
                    quant["name"],
                    task["name"],
                )
                samples = load_task(task["name"], seed, task["n_samples"], extraction_path)

                rows = []
                # notes=task["name"] enables the simple resumability query above
                with record_run(
                    experiment_id="001-quant-cliff",
                    config=per_run_config,
                    db_path=db_path,
                    notes=task["name"],
                ) as run_id:
                    for i, sample in enumerate(samples):
                        t0 = time.perf_counter()
                        output = client(
                            sample["prompt"],
                            max_tokens=task["max_tokens"],
                            temperature=base_config["inference"]["temperature"],
                            stop=["<|im_end|>"],  # stop at end-of-turn token
                        )
                        latency = time.perf_counter() - t0
                        score = score_sample(task["name"], output, sample)

                        # D-07: per-sample progress logging
                        print(
                            f"[seed={seed} quant={quant['name']} task={task['name']}]"
                            f" {i + 1}/{len(samples)} samples"
                            f"  score={score:.2f}  latency={latency:.1f}s"
                        )

                        rows.append(
                            {
                                "run_id": run_id,
                                "config_hash": config_hash,
                                "quant_level": quant["name"],
                                "task_type": task["name"],
                                "prompt": sample["prompt"],
                                "output": output,
                                "score": float(score),
                                "latency": float(latency),
                            }
                        )

                # Write results once per task run — NOT per sample (Pitfall 4)
                write_results(parquet_path, rows)
                logger.info(
                    "DONE [seed=%d quant=%s task=%s] mean_score=%.3f",
                    seed,
                    quant["name"],
                    task["name"],
                    sum(r["score"] for r in rows) / len(rows),
                )

            # Explicit VRAM cleanup before loading next GGUF (D-03)
            del client
            gc.collect()


if __name__ == "__main__":
    main()
