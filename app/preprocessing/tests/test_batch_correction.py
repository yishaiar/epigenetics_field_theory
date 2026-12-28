"""Tests for the pooled SOM-OT batch-correction adapter."""

import sys
import unittest
from types import ModuleType
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.config.config import BATCH_CORRECTION_COLUMNS
from app.preprocessing import batch_correct


class FakeSOMOT:
    """Capture estimator calls and return a deterministic marker offset."""

    constructor_kwargs: ClassVar[dict[str, object]] = {}
    fit_features: ClassVar[np.ndarray] = np.empty((0, 0))
    fit_labels: ClassVar[np.ndarray] = np.empty(0)
    transform_features: ClassVar[np.ndarray] = np.empty((0, 0))
    transform_labels: ClassVar[np.ndarray] = np.empty(0)
    nonfinite_output: ClassVar[bool] = False

    def __init__(self, **kwargs: object) -> None:
        type(self).constructor_kwargs = kwargs

    def fit(self, features: np.ndarray, labels: np.ndarray) -> None:
        type(self).fit_features = features.copy()
        type(self).fit_labels = labels.copy()

    def transform(self, features: np.ndarray, labels: np.ndarray) -> np.ndarray:
        type(self).transform_features = features.copy()
        type(self).transform_labels = labels.copy()
        corrected = features + 1
        if type(self).nonfinite_output:
            corrected[0, 0] = np.nan
        return corrected


class BatchCorrectionTests(unittest.TestCase):
    """Exercise correction behavior without running the external SOM-OT fit."""

    def setUp(self) -> None:
        FakeSOMOT.constructor_kwargs = {}
        FakeSOMOT.fit_features = np.empty((0, 0))
        FakeSOMOT.fit_labels = np.empty(0)
        FakeSOMOT.transform_features = np.empty((0, 0))
        FakeSOMOT.transform_labels = np.empty(0)
        FakeSOMOT.nonfinite_output = False
        package = ModuleType("somot_warp")
        package.__path__ = []
        module = ModuleType("somot_warp.multi_batch")
        setattr(module, "MultiBatchSOMOTWarp", FakeSOMOT)
        patcher = patch.dict(sys.modules, {"somot_warp": package, "somot_warp.multi_batch": module})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _data() -> pd.DataFrame:
        experiments = ["batch2", "batch3", "batch4_extra_treatment"]
        rows = [
            (experiment, condition, replicate)
            for experiment in experiments
            for condition in ("treated", "untreated")
            for replicate in range(2)
        ]
        return pd.DataFrame(
            {
                "cell_uid": [f"cell-{index}" for index in range(len(rows))],
                "experiment": [row[0] for row in rows],
                "condition": [row[1] for row in rows],
                "CD109": np.arange(len(rows), dtype=float),
                "DNA": np.arange(len(rows), dtype=float) * 100,
                "labels": ["basal"] * len(rows),
            }
        )

    def test_correction_preserves_existing_inputs_and_corrects_configured_markers(self) -> None:
        data = self._data()

        corrected = batch_correct(data)

        self.assertEqual(corrected["cell_uid"].tolist(), data["cell_uid"].tolist())
        pd.testing.assert_series_equal(corrected["labels"], data["labels"])
        pd.testing.assert_series_equal(corrected["DNA"], data["DNA"])
        np.testing.assert_allclose(corrected["CD109"], data["CD109"] + 1)
        np.testing.assert_array_equal(
            np.sort(FakeSOMOT.fit_features[:, 0]),
            np.sort(data["CD109"].to_numpy()),
        )
        np.testing.assert_array_equal(FakeSOMOT.transform_features, data[["CD109"]].to_numpy())
        self.assertEqual(FakeSOMOT.fit_labels.tolist(), [0] * 4 + [1] * 4 + [2] * 4)
        self.assertEqual(FakeSOMOT.transform_labels.tolist(), [0] * 4 + [1] * 4 + [2] * 4)
        self.assertEqual(FakeSOMOT.constructor_kwargs["anchor_label"], 0)
        self.assertEqual(FakeSOMOT.constructor_kwargs["n_landmarks_total"], 1200)
        self.assertEqual(FakeSOMOT.constructor_kwargs["som_grid"], (8, 8))
        self.assertIn("CD109", BATCH_CORRECTION_COLUMNS)

    def test_batch_labels_are_computed_from_observed_experiment_values(self) -> None:
        data = self._data()
        data.loc[data["experiment"] == "batch3", "experiment"] = "batch_z"
        data.loc[data["experiment"] == "batch4_extra_treatment", "experiment"] = "batch_a"

        batch_correct(data)

        self.assertEqual(FakeSOMOT.fit_labels.tolist(), [0] * 4 + [1] * 4 + [2] * 4)
        self.assertEqual(FakeSOMOT.transform_labels.tolist(), [0] * 4 + [2] * 4 + [1] * 4)
        self.assertEqual(FakeSOMOT.constructor_kwargs["anchor_label"], 0)

    def test_batch_correct_accepts_fit_cap_and_required_columns(self) -> None:
        data = self._data()

        batch_correct(
            data,
            head_size=1,
            required_columns=("experiment", "condition", "cell_uid"),
        )

        self.assertEqual(FakeSOMOT.fit_features.shape, (6, 1))

    def test_batch_correct_checks_caller_required_columns(self) -> None:
        data = self._data()

        with self.assertRaisesRegex(ValueError, "extra_metadata"):
            batch_correct(
                data,
                required_columns=("experiment", "condition", "extra_metadata"),
            )

    def test_invalid_marker_is_left_unchanged_when_another_marker_is_usable(self) -> None:
        data = self._data()
        data["CD24"] = np.arange(len(data), dtype=float)
        data.loc[0, "CD24"] = np.inf

        corrected = batch_correct(data)

        pd.testing.assert_series_equal(corrected["CD24"], data["CD24"])
        np.testing.assert_allclose(corrected["CD109"], data["CD109"] + 1)

    def test_missing_required_grouping_column_raises_value_error(self) -> None:
        data = self._data().drop(columns="experiment")

        with self.assertRaisesRegex(ValueError, "experiment"):
            batch_correct(data)

    def test_no_usable_configured_markers_raises_value_error(self) -> None:
        data = self._data().drop(columns="CD109")

        with self.assertRaisesRegex(ValueError, "No configured"):
            batch_correct(data)

    def test_empty_dataframe_raises_value_error(self) -> None:
        data = self._data().iloc[:0]

        with self.assertRaisesRegex(ValueError, "empty DataFrame"):
            batch_correct(data)

    def test_nonfinite_model_output_raises_value_error(self) -> None:
        FakeSOMOT.nonfinite_output = True

        with self.assertRaisesRegex(ValueError, "produced NaN or Inf"):
            batch_correct(self._data())


if __name__ == "__main__":
    unittest.main()
