import sqlite3
from pathlib import Path

import polars as pl


def init_db(db_path: Path) -> None:
    """Create the runs table if it doesn't exist."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            git_sha TEXT NOT NULL,
            git_dirty INTEGER NOT NULL,
            model_id TEXT NOT NULL,
            model_sha256 TEXT,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            peak_vram_gb REAL,
            seed INTEGER,
            hardware_fingerprint TEXT,
            config_json TEXT NOT NULL,
            notes TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_config_hash ON runs(config_hash)")
    conn.commit()
    conn.close()


def record_run(db_path: Path, run_metadata: dict) -> str:
    """Insert a run row, return run_id."""
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        INSERT INTO runs (
            run_id, experiment_id, config_hash, git_sha, git_dirty,
            model_id, model_sha256, started_at, ended_at, peak_vram_gb,
            seed, hardware_fingerprint, config_json, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_metadata["run_id"],
            run_metadata["experiment_id"],
            run_metadata["config_hash"],
            run_metadata["git_sha"],
            run_metadata["git_dirty"],
            run_metadata["model_id"],
            run_metadata.get("model_sha256"),
            run_metadata["started_at"],
            run_metadata.get("ended_at"),
            run_metadata.get("peak_vram_gb"),
            run_metadata.get("seed"),
            run_metadata.get("hardware_fingerprint"),
            run_metadata["config_json"],
            run_metadata.get("notes"),
        ),
    )
    conn.commit()
    conn.close()
    return run_metadata["run_id"]


def write_results(parquet_path: Path, rows: list[dict]) -> None:
    """Append per-sample results to a parquet file."""
    new_df = pl.DataFrame(rows)
    if parquet_path.exists():
        existing = pl.read_parquet(parquet_path)
        pl.concat([existing, new_df]).write_parquet(parquet_path)
    else:
        new_df.write_parquet(parquet_path)


def load_results(parquet_path: Path, run_ids: list[str] | None = None) -> pl.DataFrame:
    """Load results, optionally filtered to specific runs."""
    df = pl.read_parquet(parquet_path)
    if run_ids is not None:
        df = df.filter(pl.col("run_id").is_in(run_ids))
    return df
