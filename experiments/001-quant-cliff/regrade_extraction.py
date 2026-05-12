"""One-shot re-grader for the extraction task.

Scoring is baked into runs.parquet at inference time. After fixing
score_extraction (fence-stripping + 3-field grading), we re-score the
existing extraction outputs in place — no re-inference required.

Matches each parquet row back to its gold record by locating the email
text inside the stored chat-template prompt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from tasks.extraction import score_extraction  # noqa: E402

PARQUET = HERE / "results" / "runs.parquet"
DATASET = HERE / "data" / "extraction.jsonl"


def main() -> None:
    gold_by_email: dict[str, dict] = {}
    with DATASET.open() as f:
        for line in f:
            rec = json.loads(line)
            gold_by_email[rec["email"]] = rec["gold"]
    print(f"Loaded {len(gold_by_email)} gold records.")

    df = pl.read_parquet(PARQUET)
    ext_mask = pl.col("task_type") == "extraction"
    ext = df.filter(ext_mask)
    print(f"Re-grading {len(ext)} extraction rows...")

    new_scores: list[float] = []
    unmatched = 0
    for prompt, output in zip(ext["prompt"].to_list(), ext["output"].to_list()):
        gold = None
        for email, g in gold_by_email.items():
            if email in prompt:
                gold = g
                break
        if gold is None:
            unmatched += 1
            new_scores.append(0.0)
            continue
        new_scores.append(score_extraction(output, gold))

    if unmatched:
        print(f"WARNING: {unmatched} rows did not match any gold email.")

    new_score_col = pl.Series("score", new_scores, dtype=pl.Float64)
    ext_updated = ext.with_columns(new_score_col)
    rest = df.filter(~ext_mask)
    out = pl.concat([rest, ext_updated], how="vertical_relaxed")

    out.write_parquet(PARQUET)
    print(f"Wrote {PARQUET}")

    summary = (
        ext_updated.group_by("quant_level")
        .agg(
            pl.col("score").mean().alias("mean"),
            pl.col("score").max().alias("max"),
            (pl.col("score") > 0).sum().alias("nonzero"),
        )
        .sort("quant_level")
    )
    print(summary)


if __name__ == "__main__":
    main()
