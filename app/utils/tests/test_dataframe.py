"""Tests for reusable DataFrame utilities."""

import unittest

import pandas as pd

from app.utils import create_subset, create_xy


class DataFrameUtilityTests(unittest.TestCase):
    """Check grouped subset selection used for model fitting."""

    def test_create_xy_returns_numeric_features_and_raw_labels(self) -> None:
        data = pd.DataFrame(
            {
                "batch": ["batch2", "batch3"],
                "marker": [1.5, 2.5],
            }
        )

        features, labels = create_xy(
            data,
            feature_columns=("marker",),
            label_column="batch",
        )

        self.assertEqual(features.tolist(), [[1.5], [2.5]])
        self.assertEqual(labels.tolist(), ["batch2", "batch3"])

    def test_create_xy_rejects_nonfinite_features(self) -> None:
        data = pd.DataFrame({"batch": ["batch2"], "marker": [float("inf")]})

        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            create_xy(data, feature_columns=("marker",), label_column="batch")

    def test_create_subset_shuffles_and_caps_each_group_deterministically(self) -> None:
        data = pd.DataFrame(
            {
                "experiment": ["batch2"] * 4 + ["batch3"] * 4,
                "condition": ["treated"] * 8,
                "cell_uid": [f"cell-{index}" for index in range(8)],
            }
        )

        subset = create_subset(data, groupby_features=("experiment",), head_size=2)
        repeated_subset = create_subset(data, groupby_features=("experiment",), head_size=2)

        self.assertEqual(subset.groupby("experiment").size().to_dict(), {"batch2": 2, "batch3": 2})
        self.assertEqual(subset["cell_uid"].tolist(), repeated_subset["cell_uid"].tolist())
        self.assertEqual(len(subset), 4)

    def test_create_subset_rejects_missing_grouping_columns(self) -> None:
        data = pd.DataFrame({"cell_uid": ["cell-1"]})

        with self.assertRaisesRegex(ValueError, "Missing group-by columns"):
            create_subset(data, groupby_features=("experiment",), head_size=1)


if __name__ == "__main__":
    unittest.main()
