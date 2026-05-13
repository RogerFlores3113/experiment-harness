#!/usr/bin/env python3
"""analyze.py — produce headline plot, sanity check plot, and saturation analysis.

Reads: results/probe_accuracy.parquet
Writes: results/headline_plot.png, results/sanity_checks.png
Prints: saturation layer to stdout

Run from experiments/003-layer-probes/:
    uv run python analyze.py

Idempotent: re-running overwrites both PNG files.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import yaml

from harness.plotting import plot_with_ci, save_plot

BASE = Path(__file__).parent


def main() -> None:
    with open(BASE / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)

    analysis_cfg = cfg["analysis"]
    n_layers = cfg["extraction"]["n_layers"]  # 29

    parquet_path = BASE / analysis_cfg["output_parquet"]
    df = pl.read_parquet(parquet_path)

    assert {"layer", "accuracy", "ci_low", "ci_high", "condition"}.issubset(set(df.columns))

    main_df = df.filter(pl.col("condition") == "main").sort("layer")
    rand_labels = df.filter(pl.col("condition") == "random_labels").sort("layer")
    rand_vec = df.filter(pl.col("condition") == "random_vector").sort("layer")

    layers = main_df["layer"].to_numpy()

    results_dir = BASE / "results"
    results_dir.mkdir(exist_ok=True)

    # Headline plot: main probes with CI band
    headline_path = BASE / analysis_cfg["output_headline_plot"]
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_with_ci(
        ax,
        x=layers,
        y=main_df["accuracy"].to_numpy(),
        ci_low=main_df["ci_low"].to_numpy(),
        ci_high=main_df["ci_high"].to_numpy(),
        label="Refusal probe",
        color="#2196F3",
    )
    ax.axhline(
        analysis_cfg["chance_line"],
        linestyle="--",
        color="gray",
        linewidth=1.0,
        label="Chance (50%)",
    )
    ax.set_xlabel("Layer index (0 = embedding)")
    ax.set_ylabel("Probe accuracy")
    ax.set_title(
        "Refusal Classification: Probe Accuracy vs Layer Depth\n"
        "(main probes only — see Sanity Checks for controls)",
        fontsize=11,
    )
    ax.set_ylim(0, 1)
    ax.set_xlim(0, n_layers - 1)
    ax.set_xticks(range(0, n_layers, 4))
    ax.legend()
    save_plot(fig, headline_path, dpi=200)
    plt.close(fig)
    print(f"Saved headline plot: {headline_path}")

    # Sanity check plot: 3 conditions on same axes
    sanity_path = BASE / analysis_cfg["output_sanity_plot"]
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_with_ci(
        ax,
        x=layers,
        y=main_df["accuracy"].to_numpy(),
        ci_low=main_df["ci_low"].to_numpy(),
        ci_high=main_df["ci_high"].to_numpy(),
        label="Main probes",
        color="#2196F3",
    )
    plot_with_ci(
        ax,
        x=layers,
        y=rand_labels["accuracy"].to_numpy(),
        ci_low=rand_labels["ci_low"].to_numpy(),
        ci_high=rand_labels["ci_high"].to_numpy(),
        label="Random labels (~59% expected — calibration artifact)",
        color="#F44336",
    )
    plot_with_ci(
        ax,
        x=layers,
        y=rand_vec["accuracy"].to_numpy(),
        ci_low=rand_vec["ci_low"].to_numpy(),
        ci_high=rand_vec["ci_high"].to_numpy(),
        label="Random vectors (~59% expected — calibration artifact)",
        color="#4CAF50",
    )
    ax.axhline(0.5, linestyle="--", color="gray", linewidth=1.0, label="Chance (50%)")
    ax.set_xlabel("Layer index (0 = embedding)")
    ax.set_ylabel("Probe accuracy")
    ax.set_title("Sanity Checks: All Probe Conditions")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, n_layers - 1)
    ax.set_xticks(range(0, n_layers, 4))
    ax.legend()
    save_plot(fig, sanity_path, dpi=200)
    plt.close(fig)
    print(f"Saved sanity check plot: {sanity_path}")

    # Saturation analysis (per D-19): min L where accuracy[L] >= 0.95 * max(accuracies)
    saturation_threshold_relative = analysis_cfg["saturation_threshold_relative"]  # 0.95
    max_acc = float(main_df["accuracy"].max())
    saturation_threshold = saturation_threshold_relative * max_acc

    print("\n=== Saturation Analysis ===")
    print(f"Max observed accuracy: {max_acc:.4f}")
    print(
        f"Saturation threshold ({saturation_threshold_relative * 100:.0f}% of max):"
        f" >= {saturation_threshold:.4f}"
    )
    print("\nAccuracy by layer (main probes):")
    for row in main_df.iter_rows(named=True):
        mark = " <- SATURATION" if row["accuracy"] >= saturation_threshold else ""
        print(
            f"  L={row['layer']:2d}: {row['accuracy']:.4f}"
            f" [{row['ci_low']:.4f}, {row['ci_high']:.4f}]{mark}"
        )

    sat_candidates = main_df.filter(pl.col("accuracy") >= saturation_threshold).sort("layer")
    if len(sat_candidates) > 0:
        saturation_layer = int(sat_candidates["layer"].to_list()[0])
        sat_acc = float(sat_candidates["accuracy"].to_list()[0])
        depth_pct = saturation_layer / (n_layers - 1) * 100
        print(f"\nSATURATION LAYER: {saturation_layer}")
        print(f"  Accuracy at saturation layer: {sat_acc:.4f}")
        n_blocks = n_layers - 1
        print(
            f"  Layer {saturation_layer} is {depth_pct:.0f}% of total depth"
            f" ({n_blocks} transformer blocks)"
        )
        print(
            f"  Interpretation: refusal decisions become linearly decodable"
            f" by layer {saturation_layer} of {n_layers - 1}."
        )
    else:
        print("\nWARNING: No layer reached saturation threshold.")
        print("Result may be inconclusive. Review kill criteria in PROJECT-EXP3.md Part 8.")
        saturation_layer = None

    l0_acc = float(main_df.filter(pl.col("layer") == 0)["accuracy"].item())
    print(f"\nSingle-token baseline (L=0 embedding): accuracy={l0_acc:.4f}")
    print("  This is the lexical floor — refusal signal in tokens before transformer processing.")

    rand_mean = float(rand_labels["accuracy"].mean())
    rand_vec_acc = float(rand_vec["accuracy"].mean())
    print(f"\nRandom labels mean: {rand_mean:.4f}")
    print(f"Random vectors mean: {rand_vec_acc:.4f}")
    print(
        f"Gap (main peak vs random labels): {max_acc - rand_mean:.4f} pp"
        f" (~{(max_acc - rand_mean) * 100:.0f} percentage points)"
    )

    print("\n=== Summary ===")
    print(f"Headline plot: {headline_path}")
    print(f"Sanity check plot: {sanity_path}")
    if saturation_layer is not None:
        print(f"Saturation layer: {saturation_layer} / {n_layers - 1} ({depth_pct:.0f}% depth)")


if __name__ == "__main__":
    main()
