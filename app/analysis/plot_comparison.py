"""plot comparisons for requested metadata splits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from .curves import plot_single_curve_kde
from .splitting import get_requested_values, get_split_results


def get_split_plot_style(
    unique_split_values: Mapping[str, Sequence[object]],
    split_index: int,
) -> tuple[str, str, float, str | None]:
    """Choose the plot style from the unique metadata values for one split.

    Batch 2, 3, and 4 use blue, red, and green. Multiple or pooled batches use
    black. Treated and untreated use dashed and dotted lines; a combined
    condition uses a solid line. Basal and classic use thin and thick lines;
    both labels use medium width. One sample gets a marker based on its split
    position, while pooled samples have no marker.

    Args:
        unique_split_values: Mapping from split feature names to unique values
            among rows matching this split.
        split_index: Zero-based position of this split in the request, used to
            choose its sample marker.

    Returns:
        A tuple of color, line style, line width, and optional sample marker.
    """
    batch_colors = {
        "batch2": "blue",
        "batch3": "red",
        "batch4_extra_treatment": "green",
        "all": "black",
    }
    condition_linestyles = {"treated": "--", "untreated": ":", "all": "-"}
    label_linewidths = {"basal": 1.0, "classic": 3.0, "all": 2.0}
    sample_markers = ("s", "o", "^", "D", "v", "P", "X", "*")

    # Use the batch color for one batch, or black for pooled batches.
    batches = unique_split_values.get("experiment", [])
    batch = str(next(iter(batches))) if len(batches) == 1 else "all"
    color = batch_colors[batch]

    # Use the condition style for one condition, or solid for combined groups.
    conditions = unique_split_values.get("condition", [])
    condition = str(next(iter(conditions))) if len(conditions) == 1 else "all"
    linestyle = condition_linestyles[condition]

    # Use a subtype width for one label, or medium width for combined labels.
    labels = unique_split_values.get("labels", [])
    label = str(next(iter(labels))) if len(labels) == 1 else "all"
    linewidth = label_linewidths[label]

    # Give each single-sample split its request-ordered marker; pooled samples
    # share a curve and therefore receive no sample marker.
    single_sample = (
        len(unique_split_values.get("sample_name") or unique_split_values.get("sample", [])) == 1
    )
    sample_marker = sample_markers[split_index] if single_sample else None

    return color, linestyle, linewidth, sample_marker


def _save_comparison_figure(
    fig: Figure,
    title: str,
    output_path: str | Path,
    legend_handles: Sequence[Artist],
    legend_labels: Sequence[str],
) -> None:
    """Finish and save a marker-grid figure.

    The figure gets one shared legend, then is saved to ``output_path``,
    displayed, and closed.

    Args:
        fig: Figure containing the marker panels.
        title: Figure title.
        output_path: Destination image path as a string or ``Path``.
        legend_handles: Handles for the shared curve legend.
        legend_labels: Short labels for the shared curve legend.

    Returns:
        None.
    """
    fig.suptitle(title, fontsize=18, y=0.99)
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=min(3, len(legend_labels)),
            fontsize=11,
            frameon=False,
        )
    fig.subplots_adjust(
        left=0.055,
        right=0.985,
        bottom=0.055,
        top=0.88,
        hspace=0.55,
        wspace=0.24,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _create_marker_subplot_grid(
    cols: Sequence[str],
    figsize: tuple[float, float],
    yscale: Literal["linear", "log"],
) -> tuple[Figure, list[Axes], list[Axes]]:
    """Create marker panels with a statistics table above each KDE axis.

    Args:
        cols: Marker names, in subplot order.
        figsize: Figure size in inches.
        yscale: Y-axis scale for every marker subplot.

    Returns:
        The figure, KDE axes, and per-marker statistics axes.
    """
    ncols = 2
    nrows = int(np.ceil(len(cols) / ncols))
    figure_height = figsize[1] + nrows * 2.4
    fig = plt.figure(figsize=(figsize[0], figure_height))
    grid = fig.add_gridspec(nrows, ncols)
    subplot_axes: list[Axes] = []
    statistics_axes: list[Axes] = []

    for marker_index, subplot_marker in enumerate(cols):
        marker_grid = grid[marker_index // ncols, marker_index % ncols].subgridspec(
            2,
            1,
            height_ratios=(2.8, 3.4),
            hspace=0.12,
        )
        statistics_ax = fig.add_subplot(marker_grid[0])
        subplot_ax = fig.add_subplot(marker_grid[1])
        statistics_ax.set_axis_off()
        subplot_ax.set_yscale(yscale)
        subplot_ax.set_xlabel("Marker z-score", fontsize=12)
        subplot_ax.set_ylabel("Density", fontsize=12)
        subplot_ax.tick_params(labelsize=10)
        subplot_axes.append(subplot_ax)
        statistics_axes.append(statistics_ax)

    return fig, subplot_axes, statistics_axes


def _format_short_split_label(
    requested_values: Sequence[str],
    value_to_column: dict[str, str],
) -> str:
    """Create a readable, compact legend and statistics-table label."""
    values_by_column = {value_to_column[value]: value for value in requested_values}
    batch_names = {
        "batch2": "B2",
        "batch3": "B3",
        "batch4_extra_treatment": "B4",
    }
    parts = []
    experiment = values_by_column.get("experiment")
    if experiment is not None:
        parts.append(batch_names.get(experiment, experiment))
    elif "sample_name" in values_by_column:
        parts.append(values_by_column["sample_name"])
    else:
        parts.append("All")

    for column in ("condition", "labels"):
        value = values_by_column.get(column)
        if value is not None:
            parts.append(value)
    return " ".join(parts)


def plot_comparison_subplots(
    df: pd.DataFrame,
    splits: Sequence[Sequence[str]],
    value_to_column: dict[str, str],
    cols: list[str],
    title: str,
    output_path: str | Path,
    figsize: tuple[float, float] = (16, 12),
    yscale: Literal["linear", "log"] = "log",
) -> None:
    """Plot and export two to eight named groups across a marker grid.

    Each requested split selects rows from ``df``. The requested marker
    columns are plotted in a two-column grid, and density coordinates are
    written beside the figure when any curves can be computed.

    Args:
        df: Input table containing split features and requested markers.
        splits: Requested metadata value combinations, one per figure.
        value_to_column: Mapping from observed metadata values to source columns.
        cols: Marker columns to plot, in panel order.
        title: Figure title.
        output_path: Output figure path; the density CSV uses the same stem.
        figsize: Matplotlib figure size in inches.
        yscale: Y-axis scale for every marker panel.



    Raises:
        ValueError: If a split contains unknown values or unsupported style
            groups.
        KeyError: If a selected marker or split feature is missing from ``df``.
    """

    # Resolve aliases and validate each requested split.
    split_values = get_requested_values(splits, value_to_column)

    # Keep row indexes separate from the curve style passed to the KDE helper.
    split_df_indices = []
    split_curve_entries = []
    for split_index, requested_split in enumerate(split_values):
        split_df_ind, unique_split_values = get_split_results(
            df.copy(), requested_split, value_to_column
        )
        split_df_indices.append(split_df_ind)
        # fmt: off
        split_curve_color, split_curve_linestyle, split_curve_linewidth, split_curve_marker = get_split_plot_style(unique_split_values, split_index)  # noqa: E501
        # fmt: on
        split_label = _format_short_split_label(requested_split, value_to_column)
        split_curve_entries.append(
            (
                split_label,
                split_curve_color,
                split_curve_linestyle,
                split_curve_linewidth,
                split_curve_marker,
            )
        )

    # Create and label marker subplots before drawing curves.
    fig, axes, statistics_axes = _create_marker_subplot_grid(cols, figsize, yscale)

    # Draw each split's KDE on every marker axis and collect its density data.
    # Each curve returns a DataFrame of KDE coordinates; combine them for output.
    # density_results = []
    legend_handles_by_label: dict[str, Artist] = {}
    for subplot_ax, statistics_ax, subplot_marker in zip(axes, statistics_axes, cols):
        statistics_rows: list[tuple[str, str, str, str]] = []
        for split_df_ind, split_curve_entry in zip(
            split_df_indices, split_curve_entries, strict=True
        ):
            split_label, color, *_ = split_curve_entry
            marker_values = pd.Series(
                pd.to_numeric(df.loc[split_df_ind, subplot_marker], errors="coerce"),
                dtype="float64",
            ).dropna()
            if len(marker_values) < 2:
                continue
            plot_single_curve_kde(
                ax=subplot_ax,
                data=marker_values,
                split_curve_entries=split_curve_entry,
            )
            statistics_rows.append(
                (split_label, f"{marker_values.mean():.2f}", f"{marker_values.std():.2f}", color)
            )
        handles, labels = subplot_ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            legend_handles_by_label.setdefault(label, handle)
        if statistics_rows:
            statistics_ax.set_title(subplot_marker, loc="left", fontsize=15, fontweight="bold")
            table = statistics_ax.table(
                cellText=[
                    [label, mean, standard_deviation]
                    for label, mean, standard_deviation, _ in statistics_rows
                ],
                colLabels=["Group", "Mean", "SD"],
                colWidths=(0.58, 0.20, 0.16),
                cellLoc="left",
                colLoc="left",
                bbox=Bbox.from_bounds(0.0, 0.0, 1.0, 0.82),
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10.5)
            table.scale(1.0, 1.12)
            for column in range(3):
                table[(0, column)].set_text_props(fontweight="bold")
            for row_number, (_, _, _, color) in enumerate(statistics_rows, start=1):
                table[(row_number, 0)].get_text().set_color(color)
            for cell in table.get_celld().values():
                cell.set_linewidth(0)

    _save_comparison_figure(
        fig,
        title,
        output_path,
        list(legend_handles_by_label.values()),
        list(legend_handles_by_label),
    )
    # output_path = Path(output_path)
    # density_df = (
    #     pd.concat(density_frames, ignore_index=True) if density_frames else pd.DataFrame()
    # )
    # if not density_df.empty:
    #     density_df.to_csv(output_path.with_suffix(".csv"), index=False)
    # return density_df
