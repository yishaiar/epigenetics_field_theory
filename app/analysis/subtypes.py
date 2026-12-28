"""Summaries for biological subtype labels."""

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ValidationError


class _SubtypeRatioRow(BaseModel):
    description: str = ""
    subtype1: Literal["classical", "basal"]
    experiment1: str | list[str] | None = None
    condition1: str
    subtype2: Literal["classical", "basal"]
    experiment2: str | list[str] | None = None
    condition2: str
    mouse_count_order: Literal["auto", "side1/side2", "side2/side1"] = "auto"


def _display_batch_name(batch: object) -> str:
    if batch == "batch4_extra_treatment":
        return "batch4_extra"
    return str(batch)


def _comparison_group_label(
    experiments: str | list[str] | None,
    condition: str,
) -> str:
    if experiments is None:
        batch_label = "All batches"
    elif isinstance(experiments, str):
        batch_label = _display_batch_name(experiments)
    else:
        batch_label = " and ".join(_display_batch_name(batch) for batch in experiments)
    return f"{batch_label}; {condition}"


def _normalize_subtype_labels(data: pd.DataFrame) -> pd.Series:
    labels = data["labels"]
    normalized = labels.astype("string").str.strip().str.lower()
    numeric_labels = pd.to_numeric(labels, errors="coerce")
    normalized = normalized.mask(numeric_labels == 0, "classical")
    normalized = normalized.mask(numeric_labels == 1, "basal")
    normalized = normalized.mask(numeric_labels == -1, pd.NA)
    if not normalized.isin(["classical", "basal"]).any():
        observed_labels = labels.dropna().astype(str).unique().tolist()
        raise ValueError(f"No classical or basal labels found. Observed labels: {observed_labels}")
    return normalized


def summarize_subtype_ratios(
    data: pd.DataFrame,
    comparisons: list[dict[str, object]] | None = None,
) -> pd.DataFrame:
    """Compute one output row for each dictionary in ``comparisons``.

    Each dictionary specifies both source groups and their subtypes. An omitted
    experiment selector includes every experiment. An omitted description is
    displayed as an empty string. Numeric labels follow the annotation contract:
    0 is classical, 1 is basal, and -1 is unassigned. Missing or empty guidance
    returns an empty table.
    """
    columns = [
        "description",
        "sample1",
        "count1",
        "sample2",
        "count2",
        "total_count",
        "ratio",
        "inverse_ratio",
    ]
    if not comparisons:
        return pd.DataFrame(columns=pd.Index(columns))

    required_columns = {"experiment", "condition", "sample_name", "labels"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    normalized_labels = _normalize_subtype_labels(data)
    labeled_counts = data.assign(_subtype=normalized_labels)
    rows: list[dict[str, object]] = []
    try:
        row_guidance = [_SubtypeRatioRow.model_validate(item) for item in comparisons]
    except ValidationError as error:
        raise ValueError(f"Invalid row guidance: {error}") from error

    for guidance in row_guidance:
        group1 = labeled_counts.loc[labeled_counts["condition"] == guidance.condition1]
        group2 = labeled_counts.loc[labeled_counts["condition"] == guidance.condition2]
        if guidance.experiment1 is not None:
            experiments1 = (
                guidance.experiment1
                if isinstance(guidance.experiment1, list)
                else [guidance.experiment1]
            )
            group1 = group1.loc[group1["experiment"].isin(experiments1)]
        if guidance.experiment2 is not None:
            experiments2 = (
                guidance.experiment2
                if isinstance(guidance.experiment2, list)
                else [guidance.experiment2]
            )
            group2 = group2.loc[group2["experiment"].isin(experiments2)]

        count1 = int((group1["_subtype"] == guidance.subtype1).sum())
        count2 = int((group2["_subtype"] == guidance.subtype2).sum())
        mice1 = group1["sample_name"].nunique()
        mice2 = group2["sample_name"].nunique()
        if (
            guidance.mouse_count_order == "auto"
            and guidance.experiment1 is not None
            and guidance.experiment1 == guidance.experiment2
            and guidance.condition1 == guidance.condition2
        ):
            mouse_label = f"All({mice1})"
        elif guidance.mouse_count_order == "side1/side2":
            mouse_label = f"All({mice1}/{mice2})"
        elif guidance.mouse_count_order == "side2/side1":
            mouse_label = f"All({mice2}/{mice1})"
        else:
            mouse_label = f"All({mice1}/{mice2})"
        sample1 = (
            f"{guidance.subtype1}; "
            f"{_comparison_group_label(guidance.experiment1, guidance.condition1)}; "
            f"{mouse_label}"
        )
        sample2 = (
            f"{guidance.subtype2}; "
            f"{_comparison_group_label(guidance.experiment2, guidance.condition2)}; "
            f"{mouse_label}"
        )
        rows.append(
            {
                "description": guidance.description,
                "sample1": sample1,
                "count1": count1,
                "sample2": sample2,
                "count2": count2,
                "total_count": count1 + count2,
                "ratio": count1 / count2 if count2 else float("nan"),
                "inverse_ratio": count2 / count1 if count1 else float("nan"),
            }
        )

    return pd.DataFrame(rows, columns=pd.Index(columns))


def summarize_treatment_ratios_by_subtype(data: pd.DataFrame) -> pd.DataFrame:
    """Compare treated and untreated cell counts by batch and subtype.

    Include every basal/classical subtype for each experiment and a pooled
    ``All data`` row for each subtype. Numeric labels follow the annotation
    contract: 0 is classical, 1 is basal, and -1 is unassigned.
    """
    required_columns = {"experiment", "condition", "labels"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    normalized_labels = _normalize_subtype_labels(data)
    count_columns = ["treated_count", "untreated_count"]
    subtype_mask = normalized_labels.isin(["basal", "classical"])
    labeled_counts = data.assign(
        _subtype=normalized_labels,
        treated_count=(data["condition"] == "treated").astype(int),
        untreated_count=(data["condition"] == "untreated").astype(int),
    )
    subtype_counts = labeled_counts.loc[subtype_mask]
    batch_counts = (
        subtype_counts.groupby(["experiment", "_subtype"], observed=True)[count_columns]
        .sum()
        .reindex(
            pd.MultiIndex.from_product(
                [
                    data["experiment"].dropna().unique(),
                    ["basal", "classical"],
                ],
                names=["experiment", "_subtype"],
            ),
            fill_value=0,
        )
        .reset_index()
    )
    all_data_counts = (
        subtype_counts.groupby("_subtype", observed=True)[count_columns]
        .sum()
        .reindex(["basal", "classical"], fill_value=0)
        .reset_index()
    )
    all_data_counts["experiment"] = "All data"
    summary = pd.concat([batch_counts, all_data_counts], ignore_index=True).rename(
        columns={"experiment": "batch", "_subtype": "subtype"}
    )
    summary["total_count"] = summary["treated_count"] + summary["untreated_count"]
    summary["treated_to_untreated_ratio"] = summary["treated_count"] / summary[
        "untreated_count"
    ].replace(0, float("nan"))
    summary["untreated_to_treated_ratio"] = summary["untreated_count"] / summary[
        "treated_count"
    ].replace(0, float("nan"))
    return pd.DataFrame(
        summary[
            [
                "batch",
                "subtype",
                "treated_count",
                "untreated_count",
                "total_count",
                "treated_to_untreated_ratio",
                "untreated_to_treated_ratio",
            ]
        ]
    )
