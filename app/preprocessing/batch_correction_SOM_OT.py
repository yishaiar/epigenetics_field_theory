"""SOM-OT batch correction for pooled preprocessing tables."""

from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any

import numpy as np
import pandas as pd

from app.config.config import BATCH_CORRECTION_COLUMNS, EXPERIMENTS, METADATA_COLUMNS
from app.utils import create_subset, create_xy


def _usable_marker_columns(df: pd.DataFrame, skip_columns: Sequence[str]) -> pd.Series:
    """Select configured markers that can safely enter the SOM-OT feature matrix.

    Return a boolean Series indexed by the full configured marker list. A marker
    is true only when it is present, is not skipped, converts to numeric values,
    and has finite values in every row. Keeping the full config index lets the
    caller filter markers by name without relying on the order of a separate
    collection of retained markers. This function does not modify ``df``.
    """
    skipped = set(skip_columns)
    usable = pd.Series(
        {marker: False for marker in BATCH_CORRECTION_COLUMNS},
        dtype=bool,
    )
    for marker in BATCH_CORRECTION_COLUMNS:
        if marker in skipped or marker not in df.columns:
            continue
        values = np.asarray(pd.to_numeric(df[marker], errors="coerce"), dtype=float)
        usable.loc[marker] = np.isfinite(values).all()
    return usable


def _compute_batch_labels(
    df: pd.DataFrame, experiment_column: str = "experiment"
) -> dict[str, int]:
    """Assign stable integer labels to the distinct experiments in ``df``."""
    experiments = sorted({str(value) for value in df[experiment_column].dropna().unique()})
    return {experiment: label for label, experiment in enumerate(experiments)}


def _encode_batch_labels(
    experiment_labels: np.ndarray,
    batch_labels: Mapping[str, int],
) -> np.ndarray:
    """Encode experiment names using the labels computed for this input table."""
    try:
        return np.asarray([batch_labels[str(label)] for label in experiment_labels], dtype=int)
    except KeyError as error:
        raise ValueError(
            f"Experiment label {error.args[0]!r} has no computed batch label"
        ) from error


def _create_model(anchor_label: int) -> Any:
    """Create the SOM-OT estimator with Notebook 2's existing parameters."""
    somot_module = import_module("somot_warp.multi_batch")
    model_factory = getattr(somot_module, "MultiBatchSOMOTWarp")

    return model_factory(
        anchor_label=anchor_label,
        n_jobs=-1,
        som_verbose=True,
        pca_components=None,
        transform_kind="arcsinh",
        n_landmarks_total=1200,
        som_grid=(8, 8),
        q_grid=np.array([0, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99, 100]),
        alpha_ot=0.7,
        alpha_warp=None,
    )


def batch_correct(
    df: pd.DataFrame,
    skip_columns: Sequence[str] = METADATA_COLUMNS,
    head_size: int = 10_000,
    required_columns: Sequence[str] = ("experiment", "condition"),
) -> pd.DataFrame:
    """Fit SOM-OT on a balanced subset and correct all eligible marker rows.

    The input is the gated, pre-ArcSinh table used by Notebook 2. SOM-OT applies
    its configured ArcSinh transform internally. Rows and non-correction
    columns are preserved in the returned copy.

    Args:
        df: Gated pooled table with experiment and condition labels.
        skip_columns: Columns excluded from correction marker selection.
        head_size: Maximum number of fitting rows sampled from each
            experiment-condition group.
        required_columns: Columns that must be present before correction starts.

    Returns:
        A copy of ``df`` with usable configured correction markers corrected.

    Raises:
        ValueError: If required columns or usable markers are missing, or the
            estimator returns nonfinite or misaligned corrected values.
    """
    # Check the caller-declared schema before reading marker or experiment data.
    missing_columns = sorted(set(required_columns) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required batch-correction columns: {missing_columns}")
    if df.empty:
        raise ValueError("Cannot batch-correct an empty DataFrame")
    if head_size < 1:
        raise ValueError("head_size must be at least 1")

    # The boolean mask stays aligned to BATCH_CORRECTION_COLUMNS for stable order.
    usable_markers = _usable_marker_columns(df, skip_columns)
    marker_columns: list[str] = [
        marker for marker in BATCH_CORRECTION_COLUMNS if bool(usable_markers.loc[marker])
    ]
    if not marker_columns:
        raise ValueError("No configured batch-correction markers are present and finite")
    print("Final marker_cols_:", marker_columns)
    print("Count:", len(marker_columns))

    # Compute labels from the observed experiment names, keeping the configured
    # first experiment as the SOM-OT anchor.
    batch_labels = _compute_batch_labels(df)
    anchor_batch = EXPERIMENTS[0]
    if anchor_batch not in batch_labels:
        raise ValueError(f"Anchor experiment {anchor_batch!r} is absent from the DataFrame")

    corrected_df = df.copy()
    model = _create_model(anchor_label=batch_labels[anchor_batch])
    # Fit on a deterministic per-group sample, then transform every input row.
    subset = create_subset(
        corrected_df,
        groupby_features=("experiment", "condition"),
        head_size=head_size,
    )
    fit_features, fit_experiments = create_xy(
        subset,
        marker_columns,
        label_column="experiment",
    )
    fit_labels = _encode_batch_labels(fit_experiments, batch_labels)
    model.fit(fit_features, fit_labels)
    print("\nBatch-correction model fitted")

    features, experiments = create_xy(
        corrected_df,
        marker_columns,
        label_column="experiment",
    )
    labels = _encode_batch_labels(experiments, batch_labels)
    corrected_features = np.asarray(model.transform(features, labels))
    if corrected_features.shape != features.shape:
        raise ValueError(
            "Batch correction returned a matrix with shape "
            f"{corrected_features.shape}, expected {features.shape}"
        )
    if not np.isfinite(corrected_features).all():
        raise ValueError("Batch correction produced NaN or Inf values")

    # Assign only selected marker columns so metadata and other values stay intact.
    corrected_df.loc[:, marker_columns] = corrected_features
    return corrected_df
