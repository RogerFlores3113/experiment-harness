from collections.abc import Callable

import numpy as np
import polars as pl


def bootstrap_ci(
    values: np.ndarray,
    metric: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point_estimate, ci_low, ci_high)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_stats = np.fromiter(
        (metric(rng.choice(values, size=n, replace=True)) for _ in range(n_resamples)),
        dtype=float,
        count=n_resamples,
    )
    alpha = 1 - confidence
    ci_low = float(np.percentile(boot_stats, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))
    return float(metric(values)), ci_low, ci_high


def paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    metric: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Return (mean_diff, ci_low, ci_high, p_value).
    p_value is two-sided: 2 * min(P(diff>=0), P(diff<=0)) under resampling."""
    diffs = a - b
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_diffs = np.fromiter(
        (metric(rng.choice(diffs, size=n, replace=True)) for _ in range(n_resamples)),
        dtype=float,
        count=n_resamples,
    )
    alpha = 1 - confidence
    ci_low = float(np.percentile(boot_diffs, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_diffs, 100 * (1 - alpha / 2)))
    p_value = float(2 * min(np.mean(boot_diffs >= 0), np.mean(boot_diffs <= 0)))
    p_value = max(p_value, 1 / n_resamples)
    return float(np.mean(diffs)), ci_low, ci_high, p_value


def summary_table(
    results_by_condition: dict[str, np.ndarray],
) -> pl.DataFrame:
    """Return a tidy summary table: condition, n, mean, ci_low, ci_high."""
    rows = []
    for condition, values in results_by_condition.items():
        point, ci_low, ci_high = bootstrap_ci(values, seed=0)
        rows.append(
            {
                "condition": condition,
                "n": len(values),
                "mean": point,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return pl.DataFrame(rows)
