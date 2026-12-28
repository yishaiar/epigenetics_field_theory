"""Plot multiple one-dimensional KDE curves on a shared axis."""

from __future__ import annotations


import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes


def plot_single_curve_kde(
    ax: Axes,
    data: pd.Series | np.ndarray,
    split_curve_entries: tuple[str, str, str, float, str | None] = (
        "plot1",
        "red",
        "-",
        1.0,
        None,
    ),
) -> pd.DataFrame | None:
    """Plot one curve and return its sampled density coordinates.

    Args:
        ax: Matplotlib axis on which to draw the curve.
        data: One-dimensional marker values for the curve.
        split_curve_entries: Split label, line color, line style, line width,
            and optional sample marker. Defaults to
            ``("plot1", "red", "-", 1.0, None)``.

    Returns:
        Density coordinates for the plotted curve, or ``None`` when fewer than
        two numeric values are available.

    """
    split_label, color, linestyle, linewidth, sample_marker = split_curve_entries
    numeric_values = pd.Series(
        pd.to_numeric(pd.Series(data).copy(), errors="coerce"), dtype=float
    ).copy()
    values = numeric_values.dropna().copy()
    if len(values) < 2:
        return None

    sns.kdeplot(
        x=values,
        ax=ax,
        color=color,
        linestyle=linestyle,
        label=split_label,
        marker=sample_marker,
        common_norm=False,
    )
    curve_line = ax.lines[-1]
    curve_line.set_linewidth(linewidth)
    if sample_marker is not None:
        # Keep sample markers spaced along the KDE curve.
        curve_line.set_markevery(25)
    x, y = curve_line.get_data()
    return pd.DataFrame(
        {
            "split_label": split_label,
            "condition": split_label,
            "expression": x,
            "density": y,
        }
    )
