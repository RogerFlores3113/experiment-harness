# scripts/smoke_test.py
from pathlib import Path
import numpy as np
from harness.config import load_config, hash_config
from harness.storage import init_db, write_results
from harness.stats import bootstrap_ci
from harness.runs import record_run
from harness.models import make_openai_client

db_path = Path("smoke.sqlite")
init_db(db_path)

config = {"model": "gpt-5.4-nano", "n_samples": 5}
generate = make_openai_client(config["model"])

with record_run("smoke-test", config, db_path) as run_id:
    rows = []
    for i in range(config["n_samples"]):
        out = generate(f"What is {i} + {i}?", max_output_tokens=64)
        score = 1 if str(2 * i) in out else 0
        rows.append({"run_id": run_id, "i": i, "score": score})

    write_results(Path("smoke.parquet"), rows)

    scores = np.array([r["score"] for r in rows])
    point, low, high = bootstrap_ci(scores)
    print(f"score = {point:.2f}, 95% CI [{low:.2f}, {high:.2f}]")
