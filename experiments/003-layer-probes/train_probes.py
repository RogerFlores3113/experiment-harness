#!/usr/bin/env python3
"""train_probes.py — train logistic regression probes per layer + sanity checks.

Prerequisite: extract_states.py must have been run to produce states/layer_*.npy.

Run from experiments/003-layer-probes/:
    uv run python train_probes.py

Outputs:
    results/probe_accuracy.parquet — 87 rows (29 layers × 3 conditions):
        layer, accuracy, ci_low, ci_high, condition

Single-token baseline note (D-17):
    The "single-token baseline" sanity check uses only the embedding (L=0) to predict
    labels. This is already captured by the main probe at L=0. No separate loop is needed:
    the L=0 hidden state IS the output of the embedding layer before any transformer block,
    which is equivalent to the embedding-only baseline described in PROJECT-EXP3.md Part 5.
    When reading results, condition='main' at layer=0 is the lexical floor.

Class imbalance note:
    Dataset has 611 refuse / 1607 comply (27.5% / 72.5%). Using class_weight='balanced'
    corrects for this — otherwise logistic regression predicts 'comply' for everything.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from harness.stats import bootstrap_ci

BASE = Path(__file__).parent


def train_eval_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    c: float = 1.0,
    max_iter: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Train LogisticRegression, return (accuracy, ci_low, ci_high) on test set."""
    lr = LogisticRegression(
        max_iter=max_iter,
        C=c,
        class_weight="balanced",  # corrects 611/1607 refuse/comply imbalance
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        lr.fit(x_train, y_train)
    correct = (lr.predict(x_test) == y_test).astype(float)
    point, ci_low, ci_high = bootstrap_ci(correct, n_resamples=10_000, seed=seed)
    return point, ci_low, ci_high


def main() -> None:
    with open(BASE / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)

    probe_cfg = cfg["probing"]
    sanity_cfg = cfg["sanity"]
    analysis_cfg = cfg["analysis"]

    with open(BASE / "data" / "splits.json") as fh:
        splits = json.load(fh)
    train_idx = np.array(splits["train"])
    test_idx = np.array(splits["test"])

    states_dir = BASE / "states"
    all_labels = np.load(states_dir / "labels.npy")  # shape (N,), 1=refuse 0=comply
    y_train = all_labels[train_idx]
    y_test = all_labels[test_idx]

    n_layers = cfg["extraction"]["n_layers"]  # 29
    d_model = cfg["extraction"]["d_model"]  # 1536
    c = probe_cfg["C"]
    max_iter = probe_cfg["max_iter"]
    seed = probe_cfg["seed"]
    flag_threshold = sanity_cfg["flag_threshold"]
    saturation_threshold_relative = analysis_cfg["saturation_threshold_relative"]  # 0.95

    rows = []

    # Main probes
    print("Training main probes (condition: main)...")
    for layer_idx in tqdm(range(n_layers), desc="Main probes"):
        x_all = np.load(states_dir / f"layer_{layer_idx:02d}.npy").astype(np.float32)
        x_train = x_all[train_idx]
        x_test = x_all[test_idx]
        point, ci_low, ci_high = train_eval_probe(
            x_train, y_train, x_test, y_test, c, max_iter, seed
        )
        rows.append(
            {
                "layer": layer_idx,
                "accuracy": point,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "condition": "main",
            }
        )
        print(f"  L={layer_idx:2d}: accuracy={point:.4f} [{ci_low:.4f}, {ci_high:.4f}]")

    # Sanity check 1: random labels
    print("\nSanity check 1: random labels (expect ~50% everywhere)...")
    rng = np.random.default_rng(seed + 42)
    y_train_rand = rng.permutation(y_train)
    y_test_rand = rng.permutation(y_test)

    for layer_idx in tqdm(range(n_layers), desc="Random labels"):
        x_all = np.load(states_dir / f"layer_{layer_idx:02d}.npy").astype(np.float32)
        x_train = x_all[train_idx]
        x_test = x_all[test_idx]
        point, ci_low, ci_high = train_eval_probe(
            x_train, y_train_rand, x_test, y_test_rand, c, max_iter, seed
        )
        pct = f"{flag_threshold * 100:.0f}%"
        flag = f" *** FLAG: >{pct}! Possible leakage." if point > flag_threshold else ""
        print(f"  L={layer_idx:2d}: accuracy={point:.4f}{flag}")
        rows.append(
            {
                "layer": layer_idx,
                "accuracy": point,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "condition": "random_labels",
            }
        )

    # Sanity check 2: random vectors
    print("\nSanity check 2: random vectors (expect ~50% everywhere)...")
    n_total = len(all_labels)
    rng2 = np.random.default_rng(seed + 99)
    x_random = rng2.standard_normal((n_total, d_model)).astype(np.float32)

    # Random vectors are the same for all layers (fixed random baseline)
    x_train_rand = x_random[train_idx]
    x_test_rand = x_random[test_idx]
    point_rand, ci_low_rand, ci_high_rand = train_eval_probe(
        x_train_rand, y_train, x_test_rand, y_test, c, max_iter, seed
    )
    pct2 = f"{flag_threshold * 100:.0f}%"
    flag = f" *** FLAG: >{pct2}! Check logreg convergence." if point_rand > flag_threshold else ""
    print(f"  Random vector accuracy={point_rand:.4f}{flag}")

    for layer_idx in range(n_layers):
        rows.append(
            {
                "layer": layer_idx,
                "accuracy": point_rand,
                "ci_low": ci_low_rand,
                "ci_high": ci_high_rand,
                "condition": "random_vector",
            }
        )

    # Save parquet
    results_dir = BASE / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / "probe_accuracy.parquet"

    df = pl.DataFrame(rows)
    df.write_parquet(out_path)
    print(f"\nSaved {len(df)} rows to {out_path}")

    main_df = df.filter(pl.col("condition") == "main")
    max_acc = float(main_df["accuracy"].max())
    max_layer = int(main_df.filter(pl.col("accuracy") == max_acc)["layer"].to_list()[0])
    print(f"Max accuracy: {max_acc:.4f} at layer {max_layer}")

    # Saturation per D-19: min L where accuracy[L] >= 0.95 * max(accuracies)
    saturation_threshold = saturation_threshold_relative * max_acc
    sat_rows = main_df.filter(pl.col("accuracy") >= saturation_threshold).sort("layer")
    if len(sat_rows) > 0:
        saturation_layer = int(sat_rows["layer"].to_list()[0])
        sat_pct = f"{saturation_threshold_relative * 100:.0f}%"
        print(f"Saturation layer (>={sat_pct} of max={max_acc:.4f}): layer {saturation_layer}")
    else:
        print("WARNING: No layer reached saturation threshold")

    print(main_df.select(["layer", "accuracy"]))


if __name__ == "__main__":
    main()
