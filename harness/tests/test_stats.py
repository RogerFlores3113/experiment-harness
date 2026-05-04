import numpy as np
import polars as pl

from harness.stats import bootstrap_ci, paired_bootstrap_diff, summary_table


def test_bootstrap_ci_reproducibility():
    arr = np.random.default_rng(99).random(100)
    r1 = bootstrap_ci(arr, seed=42)
    r2 = bootstrap_ci(arr, seed=42)
    assert r1 == r2


def test_bootstrap_ci_correctness():
    arr = np.array([1.0] * 50 + [0.0] * 50)
    point, ci_low, ci_high = bootstrap_ci(arr, seed=0)
    assert abs(point - 0.5) < 1e-10
    assert 0.4 <= ci_low < 0.5 <= ci_high <= 0.6


def test_paired_bootstrap_diff_near_zero():
    a = np.ones(50)
    mean_diff, ci_low, ci_high, p_value = paired_bootstrap_diff(a, a)
    assert abs(mean_diff) < 1e-10


def test_paired_bootstrap_diff_direction():
    a = np.ones(100)
    b = np.zeros(100)
    mean_diff, ci_low, ci_high, p_value = paired_bootstrap_diff(a, b, seed=0)
    assert abs(mean_diff - 1.0) < 1e-10
    assert ci_low > 0.9
    assert p_value < 0.05


def test_paired_bootstrap_diff_reproducibility():
    a = np.random.default_rng(1).random(60)
    b = np.random.default_rng(2).random(60)
    r1 = paired_bootstrap_diff(a, b, seed=7)
    r2 = paired_bootstrap_diff(a, b, seed=7)
    assert r1 == r2


def test_summary_table_shape():
    data = {"A": np.array([1, 0, 1]), "B": np.array([1, 1, 0])}
    df = summary_table(data)
    assert isinstance(df, pl.DataFrame)
    assert df.columns == ["condition", "n", "mean", "ci_low", "ci_high"]
    assert len(df) == 2
