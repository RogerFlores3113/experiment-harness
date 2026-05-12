"""analyze.py — Statistical analysis for experiment 001: quantization cliff.

Reads results/runs.parquet, computes accuracy + 95% CI per (quant, task),
computes paired bootstrap diffs vs FP16, generates plots, writes summary_table.csv.

Run from repo root:
    python experiments/001-quant-cliff/analyze.py
"""

import csv
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from harness.plotting import plot_with_ci, save_plot  # noqa: E402
from harness.stats import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from harness.storage import load_results  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
PARQUET_PATH = RESULTS_DIR / "runs.parquet"

# Ascending bpw order (aggressive -> best k-quant); used for x-axis left-to-right
QUANT_ORDER = ["q3_k_m", "q4_k_m", "q5_k_m", "q8_0"]
QUANT_BPW = {
    "q8_0": 8.5,
    "q5_k_m": 5.7,
    "q4_k_m": 4.8,
    "q3_k_m": 3.9,
}
# Q8_0 is the highest-quality reference quant (fp16 excluded — exceeds VRAM budget)
REFERENCE_QUANT = "q8_0"
TASK_ORDER = ["gsm8k", "triviaqa", "extraction"]
TASK_LABELS = {
    "gsm8k": "GSM8K (math)",
    "triviaqa": "TriviaQA (QA)",
    "extraction": "Extraction (JSON)",
}


def _compute_ci_results(df: pl.DataFrame) -> dict[str, dict[str, dict]]:
    """Return nested dict results[quant][task] = {mean, ci_low, ci_high, n}."""
    results: dict[str, dict[str, dict]] = {}
    for quant in QUANT_ORDER:
        for task in TASK_ORDER:
            scores = df.filter((pl.col("quant_level") == quant) & (pl.col("task_type") == task))[
                "score"
            ].to_numpy()
            if len(scores) == 0:
                continue
            point, ci_low, ci_high = bootstrap_ci(scores, n_resamples=10_000, seed=42)
            if quant not in results:
                results[quant] = {}
            results[quant][task] = {
                "mean": point,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n": len(scores),
            }
    return results


def _write_summary_csv(
    results: dict[str, dict[str, dict]],
    path: Path,
) -> None:
    """Write summary_table.csv (overwrite — D-13 idempotency)."""
    fieldnames = ["quant", "task", "bpw", "mean", "ci_low", "ci_high", "n"]
    rows = []
    for quant in QUANT_ORDER:
        for task in TASK_ORDER:
            if quant not in results or task not in results[quant]:
                continue
            r = results[quant][task]
            rows.append(
                {
                    "quant": quant,
                    "task": task,
                    "bpw": QUANT_BPW[quant],
                    "mean": round(r["mean"], 6),
                    "ci_low": round(r["ci_low"], 6),
                    "ci_high": round(r["ci_high"], 6),
                    "n": r["n"],
                }
            )
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote summary_table.csv (%d rows)", len(rows))


def _compute_paired_diffs(df: pl.DataFrame) -> None:
    """Log paired bootstrap diffs for each quant vs Q8_0 (highest-quality k-quant reference)."""
    for task in TASK_ORDER:
        ref_scores = df.filter(
            (pl.col("quant_level") == REFERENCE_QUANT) & (pl.col("task_type") == task)
        )["score"].to_numpy()
        if len(ref_scores) == 0:
            continue
        for quant in QUANT_ORDER:
            if quant == REFERENCE_QUANT:
                continue
            quant_scores = df.filter(
                (pl.col("quant_level") == quant) & (pl.col("task_type") == task)
            )["score"].to_numpy()
            if len(quant_scores) == 0:
                continue
            # Align lengths if seeds differ (take min)
            min_len = min(len(ref_scores), len(quant_scores))
            mean_diff, ci_low, ci_high, p_value = paired_bootstrap_diff(
                ref_scores[:min_len],
                quant_scores[:min_len],
                n_resamples=10_000,
                seed=42,
            )
            logger.info(
                "Q8_0 vs %s on %s: diff=%.3f [%.3f, %.3f] p=%.4f",
                quant,
                task,
                mean_diff,
                ci_low,
                ci_high,
                p_value,
            )


def _generate_headline_plot(
    results: dict[str, dict[str, dict]],
    path: Path,
) -> None:
    """Accuracy vs bpw plot with CI bands, one line per task."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xscale("log")

    for task in TASK_ORDER:
        available = [q for q in QUANT_ORDER if q in results and task in results[q]]
        if not available:
            continue
        bpw_vals = np.array([QUANT_BPW[q] for q in available])
        y_vals = np.array([results[q][task]["mean"] for q in available])
        ci_low_vals = np.array([results[q][task]["ci_low"] for q in available])
        ci_high_vals = np.array([results[q][task]["ci_high"] for q in available])
        plot_with_ci(ax, bpw_vals, y_vals, ci_low_vals, ci_high_vals, label=TASK_LABELS[task])

    ax.set_xlabel("Bits per weight (bpw)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Qwen2.5-7B-Instruct: accuracy vs quantization level")
    ax.set_ylim(0, 1)
    ax.legend()

    ax.set_xticks([QUANT_BPW[q] for q in QUANT_ORDER])
    ax.set_xticklabels(
        [f"{q}\n({QUANT_BPW[q]})" for q in QUANT_ORDER],
        fontsize=8,
    )

    save_plot(fig, path, dpi=200)
    plt.close(fig)
    logger.info("Wrote headline_plot.png")


def _generate_latency_plot(df: pl.DataFrame, path: Path) -> None:
    """Median latency vs bpw bar plot."""
    latency_medians: dict[str, float] = {}
    for quant in QUANT_ORDER:
        latencies = df.filter(pl.col("quant_level") == quant)["latency"].to_numpy()
        if len(latencies) > 0:
            latency_medians[quant] = float(np.median(latencies))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_xscale("log")

    bpw_vals = [QUANT_BPW[q] for q in QUANT_ORDER if q in latency_medians]
    med_vals = [latency_medians[q] for q in QUANT_ORDER if q in latency_medians]

    ax.plot(bpw_vals, med_vals, marker="o")
    ax.set_xlabel("Bits per weight (bpw)")
    ax.set_ylabel("Median latency (s)")
    ax.set_title("Inference latency vs quantization level")

    save_plot(fig, path, dpi=200)
    plt.close(fig)
    logger.info("Wrote latency_plot.png")


def main() -> None:
    if not PARQUET_PATH.exists():
        print(
            f"ERROR: Parquet file not found at {PARQUET_PATH}\n"
            "Run experiments/001-quant-cliff/run.py first to generate results.",
            file=sys.stderr,
        )
        sys.exit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_results(PARQUET_PATH)
    logger.info("Loaded %d rows from %s", len(df), PARQUET_PATH)

    results = _compute_ci_results(df)

    _write_summary_csv(results, RESULTS_DIR / "summary_table.csv")

    _compute_paired_diffs(df)

    _generate_headline_plot(results, RESULTS_DIR / "headline_plot.png")

    _generate_latency_plot(df, RESULTS_DIR / "latency_plot.png")

    print("Analysis complete. Plots written to results/")


if __name__ == "__main__":
    main()
