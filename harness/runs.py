from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import subprocess
import uuid
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

from harness.config import hash_config
from harness.storage import init_db
from harness.storage import record_run as _store_run

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def record_run(
    experiment_id: str,
    config: dict,
    db_path: Path,
    notes: str = "",
) -> Generator[str, None, None]:
    """Context manager. Yields run_id. On exit, finalizes the run row."""
    run_id = str(uuid.uuid4())
    started_at = datetime.now(UTC).isoformat()
    config_hash = hash_config(config)

    # Capture git state
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty_out = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        git_dirty = 1 if dirty_out else 0
    except Exception as e:
        logger.warning("Could not capture git state: %s", e)
        git_sha = "unknown"
        git_dirty = 0

    # Capture hardware fingerprint
    try:
        hardware_fingerprint = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception as e:
        logger.warning("Could not capture hardware fingerprint: %s", e)
        hardware_fingerprint = None

    run_metadata = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "config_hash": config_hash,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "model_id": config.get("model", "unknown"),
        "model_sha256": None,
        "started_at": started_at,
        "ended_at": None,
        "peak_vram_gb": None,
        "seed": config.get("seed"),
        "hardware_fingerprint": hardware_fingerprint,
        "config_json": json.dumps(config),
        "notes": notes,
    }

    init_db(db_path)
    _store_run(db_path, run_metadata)

    try:
        yield run_id
    finally:
        ended_at = datetime.now(UTC).isoformat()
        try:
            import torch

            peak_vram = torch.cuda.max_memory_allocated() / 1e9
        except Exception as e:
            logger.warning("Could not capture peak VRAM: %s", e)
            peak_vram = None

        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "UPDATE runs SET ended_at=?, peak_vram_gb=? WHERE run_id=?",
            (ended_at, peak_vram, run_id),
        )
        conn.commit()
        conn.close()
