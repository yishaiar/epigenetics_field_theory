"""Biological comparisons and expression-distribution analysis."""

from .plot_comparison import (
    get_split_plot_style,
    plot_comparison_subplots,
)
from .splitting import (
    get_requested_values,
    get_split_results,
    get_value_to_column,
)
from .subtypes import summarize_subtype_ratios, summarize_treatment_ratios_by_subtype

__all__ = [
    "plot_comparison_subplots",
    # "plot_kde_curves_subplot",
    "get_split_plot_style",
    "get_requested_values",
    "get_split_results",
    "get_value_to_column",
    "summarize_subtype_ratios",
    "summarize_treatment_ratios_by_subtype",
]
