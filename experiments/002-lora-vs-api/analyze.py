"""Analysis script for Experiment 002 — LoRA vs API Baselines.

Computes:
- 95% bootstrap CI per condition (harness.stats.bootstrap_ci)
- Paired bootstrap diff: LoRA vs each API baseline (harness.stats.paired_bootstrap_diff)
- Amortized cost + break-even inference volume
- Latency p50/p95 per condition
- headline_plot.png: bar chart with CI error bars
- cost_scatter.png: cost vs F1 scatter
- comparison_table.parquet: full comparison table

Usage:
    cd experiments/002-lora-vs-api
    python analyze.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from harness.plotting import plot_with_ci, save_plot, setup_style  # noqa: E402,F401
from harness.stats import bootstrap_ci, paired_bootstrap_diff  # noqa: E402

# Re-apply style (idempotent; plot_with_ci import already triggers setup_style)
setup_style()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"

# Cost rates (gpt-5.4-mini, gpt-5.4-nano). Update with actual rates at writeup time.
# Source: OpenAI pricing as of 2026-05 (estimated, $/M tokens).
COST_RATES = {
    "gpt-5.4-mini": {"input_per_m": 0.15, "output_per_m": 0.60},
    "gpt-5.4-nano": {"input_per_m": 0.075, "output_per_m": 0.30},
}
# Approximate tokens per eval call (input + output)
AVG_INPUT_TOKENS = 300  # zero-shot prompt with schema doc + email
AVG_OUTPUT_TOKENS = 80  # JSON extraction
AVG_INPUT_TOKENS_FEWSHOT = 700  # few-shot prompt is longer


def compute_api_cost_per_1k(model: str, mode: str) -> float:
    """Estimated API cost per 1000 inference calls (USD)."""
    rates = COST_RATES.get(model, {"input_per_m": 0.15, "output_per_m": 0.60})
    in_tok = AVG_INPUT_TOKENS_FEWSHOT if mode == "few_shot" else AVG_INPUT_TOKENS
    cost_per_call = (
        in_tok * rates["input_per_m"] + AVG_OUTPUT_TOKENS * rates["output_per_m"]
    ) / 1_000_000
    return cost_per_call * 1000


def compute_lora_cost_per_1k() -> float:
    """Local inference cost per 1000 calls (electricity only).

    Assumes ~2s/inference @ 320W = ~0.000178 kWh per call @ $0.15/kWh ≈ $0.000027/call.
    Rounded up to $0.03/1K to account for cooling/overhead.
    """
    return 0.03


def compute_break_even(
    api_cost_per_1k: float,
    lora_cost_per_1k: float = 0.03,
    training_cost_usd: float = 1200.0,
) -> float:
    """Return number of inferences to break even on training cost."""
    savings_per_inference = (api_cost_per_1k - lora_cost_per_1k) / 1000
    if savings_per_inference <= 0:
        return float("inf")
    return training_cost_usd / savings_per_inference


def main() -> None:
    config = yaml.safe_load((BASE_DIR / "config.yaml").read_text())
    n_resamples = config["metrics"]["bootstrap_n_resamples"]
    boot_seed = config["metrics"]["bootstrap_seed"]

    # ── Load results ─────────────────────────────────────────────────────────
    api_df = pl.read_parquet(RESULTS_DIR / "api_results.parquet")
    lora_df = pl.read_parquet(RESULTS_DIR / "lora_results.parquet")

    logger.info(
        "API results: %d rows, conditions: %s",
        len(api_df),
        api_df["condition"].unique().to_list(),
    )
    logger.info(
        "LoRA results: %d rows, seeds: %s",
        len(lora_df),
        sorted(lora_df["seed"].unique().to_list()),
    )

    # ── LoRA: average per-example F1 across 3 seeds ──────────────────────────
    # For CIs: take per-example mean across seeds, then bootstrap over examples.
    lora_by_example = (
        lora_df.group_by("example_idx")
        .agg(
            pl.col("field_f1").mean().alias("mean_field_f1"),
            pl.col("strict_correct").mean().alias("mean_strict_correct"),
            pl.col("valid_json").mean().alias("mean_valid_json"),
            pl.col("latency_sec").mean().alias("mean_latency_sec"),
        )
        .sort("example_idx")
    )
    lora_f1_arr = lora_by_example["mean_field_f1"].to_numpy()
    lora_latency_arr = lora_by_example["mean_latency_sec"].to_numpy()

    # ── Bootstrap CIs per condition ──────────────────────────────────────────
    conditions: list[dict] = []

    # LoRA
    lora_point, lora_ci_low, lora_ci_high = bootstrap_ci(
        lora_f1_arr, n_resamples=n_resamples, seed=boot_seed
    )
    lora_latency_p50 = float(np.percentile(lora_latency_arr, 50))
    lora_latency_p95 = float(np.percentile(lora_latency_arr, 95))
    lora_cost_per_1k = compute_lora_cost_per_1k()
    conditions.append(
        {
            "condition": "lora (Qwen2.5-1.5B, best config x 3 seeds)",
            "n": len(lora_f1_arr),
            "mean_field_f1": lora_point,
            "ci_low": lora_ci_low,
            "ci_high": lora_ci_high,
            "valid_json_rate": float(lora_df["valid_json"].mean()),
            "strict_all_correct": float(lora_by_example["mean_strict_correct"].mean()),
            "latency_p50_sec": lora_latency_p50,
            "latency_p95_sec": lora_latency_p95,
            "cost_per_1k_usd": lora_cost_per_1k,
            "model": "Qwen/Qwen2.5-1.5B-Instruct + LoRA",
            "mode": "fine_tuned",
            "paired_diff_vs_lora": None,
            "paired_ci_low": None,
            "paired_ci_high": None,
            "paired_p_value": None,
            "break_even_inferences": None,
        }
    )

    # API conditions
    api_condition_map = {
        "gpt-5.4-mini_zero_shot": ("gpt-5.4-mini", "zero_shot"),
        "gpt-5.4-mini_few_shot_5": ("gpt-5.4-mini", "few_shot"),
        "gpt-5.4-nano_zero_shot": ("gpt-5.4-nano", "zero_shot"),
    }
    for cond_name in sorted(api_df["condition"].unique().to_list()):
        cond_df = api_df.filter(pl.col("condition") == cond_name).sort("example_idx")
        f1_arr = cond_df["field_f1"].to_numpy()
        latency_arr = cond_df["latency_sec"].to_numpy()

        # Assertion: paired arrays must align on example_idx
        assert len(f1_arr) == len(lora_f1_arr), (
            f"Length mismatch for paired bootstrap: lora={len(lora_f1_arr)}, "
            f"{cond_name}={len(f1_arr)}"
        )

        point, ci_low, ci_high = bootstrap_ci(f1_arr, n_resamples=n_resamples, seed=boot_seed)
        # Paired diff: LoRA - API (positive = LoRA wins)
        mean_diff, d_ci_low, d_ci_high, p_value = paired_bootstrap_diff(
            lora_f1_arr, f1_arr, n_resamples=n_resamples, seed=boot_seed
        )

        model_id, mode = api_condition_map.get(cond_name, ("unknown", "unknown"))
        api_cost = compute_api_cost_per_1k(model_id, mode)
        break_even = compute_break_even(api_cost, lora_cost_per_1k=lora_cost_per_1k)

        conditions.append(
            {
                "condition": cond_name,
                "n": len(f1_arr),
                "mean_field_f1": point,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "valid_json_rate": float(cond_df["valid_json"].mean()),
                "strict_all_correct": float(cond_df["strict_correct"].mean()),
                "latency_p50_sec": float(np.percentile(latency_arr, 50)),
                "latency_p95_sec": float(np.percentile(latency_arr, 95)),
                "cost_per_1k_usd": api_cost,
                "model": model_id,
                "mode": mode,
                "paired_diff_vs_lora": mean_diff,
                "paired_ci_low": d_ci_low,
                "paired_ci_high": d_ci_high,
                "paired_p_value": p_value,
                "break_even_inferences": break_even,
            }
        )
        logger.info(
            "%s: field_f1=%.4f [%.4f, %.4f] | paired_diff_vs_lora=%.4f [%.4f, %.4f] (p=%.4f)",
            cond_name,
            point,
            ci_low,
            ci_high,
            mean_diff,
            d_ci_low,
            d_ci_high,
            p_value,
        )

    # ── Write comparison table ───────────────────────────────────────────────
    comp_df = pl.DataFrame(conditions)
    comp_df.write_parquet(RESULTS_DIR / "comparison_table.parquet")
    logger.info("Saved comparison_table.parquet")

    # ── Headline bar chart ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    cond_labels = []
    for c in conditions:
        name = c["condition"]
        if name.startswith("lora"):
            cond_labels.append("LoRA\n(Qwen2.5-1.5B)")
        else:
            cond_labels.append(
                name.replace("gpt-5.4-mini_", "gpt-5.4-mini\n").replace(
                    "gpt-5.4-nano_", "gpt-5.4-nano\n"
                )
            )

    f1_means = np.array([c["mean_field_f1"] for c in conditions])
    f1_ci_low = np.array([c["ci_low"] for c in conditions])
    f1_ci_high = np.array([c["ci_high"] for c in conditions])
    colors = ["#2196F3"] + ["#FF9800", "#E91E63", "#4CAF50"][: len(conditions) - 1]

    x = np.arange(len(conditions))
    bars = ax.bar(x, f1_means, color=colors, alpha=0.85, zorder=3)
    ax.errorbar(
        x,
        f1_means,
        yerr=[f1_means - f1_ci_low, f1_ci_high - f1_means],
        fmt="none",
        color="black",
        capsize=5,
        linewidth=1.5,
        zorder=4,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, rotation=0, ha="center", fontsize=9)
    ax.set_ylabel("Mean Field F1", fontsize=11)
    ax.set_title(
        "Exp 002: LoRA vs API Baselines — Field F1 with 95% CI\n"
        "(10K bootstrap resamples, n=300 test examples)",
        fontsize=11,
    )
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    for bar, mean in zip(bars, f1_means, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    save_plot(fig, RESULTS_DIR / "headline_plot.png")
    plt.close(fig)
    logger.info("Saved headline_plot.png")

    # ── Cost scatter ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for cond, color in zip(conditions, colors, strict=True):
        ax.scatter(
            cond["cost_per_1k_usd"],
            cond["mean_field_f1"],
            s=120,
            color=color,
            edgecolors="black",
            linewidths=0.7,
            zorder=3,
            label=cond["condition"],
        )
        ax.errorbar(
            cond["cost_per_1k_usd"],
            cond["mean_field_f1"],
            yerr=[
                [cond["mean_field_f1"] - cond["ci_low"]],
                [cond["ci_high"] - cond["mean_field_f1"]],
            ],
            fmt="none",
            color=color,
            alpha=0.6,
            capsize=4,
            zorder=2,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1K Inferences (USD, log scale)", fontsize=11)
    ax.set_ylabel("Mean Field F1", fontsize=11)
    ax.set_title("Cost vs Accuracy — LoRA vs API Baselines", fontsize=11)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.grid(alpha=0.3, zorder=0)
    fig.tight_layout()

    save_plot(fig, RESULTS_DIR / "cost_scatter.png")
    plt.close(fig)
    logger.info("Saved cost_scatter.png")

    # ── Print summary ────────────────────────────────────────────────────────
    print("\n=== COMPARISON TABLE ===")
    print(
        comp_df.select(
            [
                "condition",
                "mean_field_f1",
                "ci_low",
                "ci_high",
                "valid_json_rate",
                "latency_p50_sec",
                "cost_per_1k_usd",
                "paired_p_value",
            ]
        )
        .to_pandas()
        .to_string()
    )

    gpt_mini_zero = next(
        c for c in conditions if "zero_shot" in c["condition"] and "mini" in c["condition"]
    )
    be = gpt_mini_zero["break_even_inferences"]
    print(
        f"\nBreak-even vs gpt-5.4-mini zero-shot: {be:,.0f} inferences "
        f"($1200 training cost amortized; LoRA inference @ "
        f"${lora_cost_per_1k}/1K)"
    )


if __name__ == "__main__":
    main()
