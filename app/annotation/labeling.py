"""Manual and XGBoost labeling copied from active source notebook cells."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder


from app.utils.xgboost import fit_xgboost_classifier, predict_xgboost_classifier


def predict_noise_xgboost(
    data: pd.DataFrame,
    labels: pd.Series,
    features: List[str],
    n_estimators: int = 100,
    max_depth: int = 3,
    learning_rate: float = 0.1,
    random_state: int = 42,
    n_jobs: int = 1,
    noise=-1,
) -> tuple[np.ndarray, np.ndarray | None, XGBClassifier | None, LabelEncoder | None]:
    """Train from manual labels, then predict labels and probabilities for every row.

    Args:
        data: Table containing the selected classifier feature columns.
        labels: Manual labels aligned with ``data``; -1 marks unassigned rows.
        n_estimators: Number of boosting rounds.
        max_depth: Maximum tree depth.
        learning_rate: Boosting learning rate.
        random_state: Seed for classifier training.
        n_jobs: Number of parallel workers.
        features: Optional feature columns; by default, all numeric, nonmetadata
            columns except UMAP coordinates.

    Returns:
        Predicted labels, probabilities aligned with every input row (or
        ``None`` for single-class training), and the fitted classifier (or
        ``None`` for single-class training).

    Raises:
        ValueError: If labels are misaligned or there are no labeled cells.
    """

    matrix = data[features].to_numpy(dtype=np.float32)
    values = np.asarray(labels, dtype=int)
    if len(matrix) != len(values):
        raise ValueError("Label count must match expression row count")
    train_mask = values != noise
    clusters = np.unique(values[train_mask])
    if len(clusters) == 0:
        raise ValueError("No manually labeled cells remain for XGBoost training")
    if len(clusters) == 1:
        return np.full(len(values), clusters[0], dtype=int), None, None, None

    model, encoder = fit_xgboost_classifier(
        matrix[train_mask],
        values[train_mask],
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    predicted_labels, probabilities = predict_xgboost_classifier(model, data, features, encoder)
    return predicted_labels, probabilities, model, encoder
