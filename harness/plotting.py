from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np


def setup_style() -> None:
    """Apply a clean rcParams style. Call once at import time."""
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.dpi": 100,
        }
    )


def save_plot(fig: matplotlib.figure.Figure, path: Path, dpi: int = 200) -> None:
    """Save a figure as PNG with consistent settings."""
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")


def plot_with_ci(
    ax: matplotlib.axes.Axes,
    x: np.ndarray,
    y: np.ndarray,
    ci_low: np.ndarray,
    ci_high: np.ndarray,
    label: str,
    color: str | None = None,
) -> None:
    """Plot a line with a shaded CI band."""
    if color is not None:
        (line,) = ax.plot(x, y, label=label, color=color)
    else:
        (line,) = ax.plot(x, y, label=label)
    ax.fill_between(x, ci_low, ci_high, alpha=0.25, color=line.get_color())


# Apply style at import time
setup_style()
