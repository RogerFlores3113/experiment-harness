"""Run 3 final seeds with the best (r, lr) config from results/best_config.json.

Copies the best adapter from each run to adapters/seed_{0,1,2}/.
Writes results/final_run_summary.json with val_loss per seed.

Usage (run from experiments/002-lora-vs-api/):
    python run_final_seeds.py
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from train import run_training  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ADAPTER_FILE_PATTERNS = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "tokenizer*",
    "special_tokens_map.json",
    "chat_template.jinja",
]


def _find_best_checkpoint(output_dir: Path) -> Path:
    ckpts = sorted(
        output_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if ckpts:
        return ckpts[-1]
    return output_dir


def main():
    best_cfg = json.loads((BASE_DIR / "results" / "best_config.json").read_text())
    best_r = int(best_cfg["r"])
    best_lr = float(best_cfg["lr"])
    logger.info("Final runs with r=%d, lr=%.0e x 3 seeds", best_r, best_lr)

    adapters_root = BASE_DIR / "adapters"
    adapters_root.mkdir(exist_ok=True)

    final_results = []
    for seed in [0, 1, 2]:
        logger.info("=== Final run seed=%d ===", seed)
        result = run_training({"lora.r": best_r, "training.lr": best_lr, "training.seed": seed})
        output_dir = Path(result["output_dir"])
        adapter_dst = adapters_root / f"seed_{seed}"
        adapter_dst.mkdir(parents=True, exist_ok=True)

        src = _find_best_checkpoint(output_dir)
        copied = []
        for pattern in ADAPTER_FILE_PATTERNS:
            for f in src.glob(pattern):
                shutil.copy2(f, adapter_dst / f.name)
                copied.append(f.name)
        logger.info("Copied %d files from %s -> %s", len(copied), src, adapter_dst)

        seed_meta = {
            "seed": seed,
            "r": best_r,
            "lr": best_lr,
            "val_loss": float(result["val_loss"]),
            "run_name": result["run_name"],
            "source_dir": str(src),
            "copied_files": copied,
        }
        (adapter_dst / "seed_meta.json").write_text(json.dumps(seed_meta, indent=2))
        final_results.append(
            {
                "seed": seed,
                "val_loss": float(result["val_loss"]),
                "adapter_dir": str(adapter_dst),
                "run_name": result["run_name"],
            }
        )
        logger.info("Seed %d: val_loss=%.4f -> %s", seed, result["val_loss"], adapter_dst)

    (BASE_DIR / "results" / "final_run_summary.json").write_text(
        json.dumps(final_results, indent=2)
    )
    logger.info("Final runs complete. Adapters in adapters/seed_{0,1,2}/")


if __name__ == "__main__":
    main()
