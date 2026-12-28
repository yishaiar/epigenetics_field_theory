"""Reusable DataFrame-to-model helpers."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def create_xy(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    label_column: str = "experiment",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert DataFrame features and labels into model-ready arrays.

    Args:
        df: Rows from which model features and labels are read.
        feature_columns: Ordered columns to convert into the numeric feature matrix.
        label_column: Column containing one label for each feature row.

    Returns:
        A finite numeric feature matrix and its row-aligned label array.

    Raises:
        ValueError: If any feature value is NaN or infinite.
    """
    features = df[list(feature_columns)].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("X contains NaN or Inf values")

    labels = df[label_column].to_numpy()
    print("\nClean X shape:", features.shape)
    print("NaN values:", np.isnan(features).sum())
    print("Inf values:", np.isinf(features).sum())
    print("Minimum:", features.min())
    print("Maximum:", features.max())
    return features, labels


def create_subset(
    df: pd.DataFrame,
    groupby_features: Sequence[str],
    head_size: int,
) -> pd.DataFrame:
    """Shuffle rows within groups and select the capped subset used for fitting.

    Each group is randomly shuffled with a fixed seed, then at most ``head_size``
    rows are retained. In batch correction, this subset is passed to the model's
    ``fit`` method; the complete input DataFrame is transformed after fitting.

    Args:
        df: Full input table from which fitting rows are sampled.
        groupby_features: Columns defining independent sampling groups.
        head_size: Maximum number of rows retained from each group.

    Returns:
        A DataFrame containing the sampled fitting rows in grouped order.

    Raises:
        ValueError: If any grouping column is missing from ``df``.
    """
    group_columns = list(groupby_features)
    missing_columns = sorted(set(group_columns) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing group-by columns: {missing_columns}")
    sampled = df.groupby(group_columns, group_keys=False).sample(frac=1, random_state=42)
    subset = sampled.groupby(group_columns, group_keys=False).head(head_size)
    if not isinstance(subset, pd.DataFrame):
        raise TypeError("Expected a DataFrame when creating a grouped subset")
    return subset
