import sqlite3

from harness.storage import init_db, load_results, record_run, write_results

RUN_METADATA = {
    "run_id": "test-run-001",
    "experiment_id": "001-quant-cliff",
    "config_hash": "abcd1234abcd1234",
    "git_sha": "deadbeef",
    "git_dirty": 0,
    "model_id": "test-model-q4",
    "model_sha256": None,
    "started_at": "2026-05-04T00:00:00+00:00",
    "ended_at": None,
    "peak_vram_gb": None,
    "seed": 42,
    "hardware_fingerprint": None,
    "config_json": '{"model": "test"}',
    "notes": None,
}


def test_init_db_creates_runs_table(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert "runs" in tables


def test_record_run_inserts_row(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    returned_id = record_run(db_path, RUN_METADATA)
    assert returned_id == "test-run-001"
    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT run_id FROM runs WHERE run_id = ?", ("test-run-001",)).fetchone()
    conn.close()
    assert row is not None
    assert row[0] == "test-run-001"


def test_write_results_append(tmp_path):
    parquet_path = tmp_path / "results.parquet"
    rows1 = [{"run_id": "run-1", "score": 1.0}]
    rows2 = [{"run_id": "run-2", "score": 0.0}, {"run_id": "run-2", "score": 1.0}]
    write_results(parquet_path, rows1)
    write_results(parquet_path, rows2)
    df = load_results(parquet_path)
    assert len(df) == 3


def test_load_results_filter_by_run_id(tmp_path):
    parquet_path = tmp_path / "results.parquet"
    rows = [
        {"run_id": "run-A", "score": 1.0},
        {"run_id": "run-B", "score": 0.5},
        {"run_id": "run-A", "score": 0.8},
    ]
    write_results(parquet_path, rows)
    df = load_results(parquet_path, run_ids=["run-A"])
    assert len(df) == 2
    assert all(df["run_id"] == "run-A")
