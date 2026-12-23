"""Test threshold fitting, serialization, and operational validation."""

import numpy as np
import pytest

from src.experiments.calibration import (
    calibrate_node_thresholds,
    cross_fitted_probabilities,
    validate_leaf_thresholds,
)
from src.models.ds_mass_function import DSMassFunction


def test_calibration_excludes_zero_operational_thresholds():
    engine = DSMassFunction.for_hierarchy(
        {"root": ["rare", "common"], "rare": [], "common": []}
    )
    thresholds = calibrate_node_thresholds(
        np.asarray([[0.0, 1.0], [0.0, 1.0]]),
        ["rare", "common"],
        ["rare", "common"],
        engine,
        grid_size=2,
        minimum_threshold=0.01,
    )

    assert thresholds["rare"].threshold >= 0.01
    assert thresholds["common"].threshold >= 0.01


def test_leaf_threshold_contract_rejects_zero_and_missing_values():
    with pytest.raises(ValueError, match="operational floor"):
        validate_leaf_thresholds({"rare": 0.0}, ["rare"])
    with pytest.raises(ValueError, match="missing leaf"):
        validate_leaf_thresholds({"rare": 0.2}, ["rare", "common"])


def test_leaf_threshold_contract_accepts_the_configured_floor():
    validate_leaf_thresholds({"rare": 0.01}, ["rare"], minimum_threshold=0.01)
    with pytest.raises(ValueError, match="operational floor"):
        validate_leaf_thresholds({"rare": 0.009}, ["rare"], minimum_threshold=0.01)


def test_compatibility_threshold_contract_can_allow_zero_explicitly():
    validate_leaf_thresholds(
        {"rare": 0.0},
        ["rare"],
        minimum_threshold=0.0,
        allow_zero=True,
    )


def test_threshold_contract_rejects_a_structurally_non_committing_cell():
    with pytest.raises(ValueError, match="commitment gate"):
        validate_leaf_thresholds(
            {"rare": 0.0, "common": 0.0},
            ["rare", "common"],
            minimum_threshold=0.0,
            allow_zero=True,
        )


def test_threshold_contract_has_an_explicit_degenerate_cell_escape_hatch():
    validate_leaf_thresholds(
        {"rare": 0.0, "common": 0.0},
        ["rare", "common"],
        minimum_threshold=0.0,
        allow_zero=True,
        allow_non_committing_cell=True,
    )


def test_cross_fitted_probabilities_cover_each_row_out_of_fold():
    trained_rows: list[set[int]] = []

    class FakeClassifier:
        def train(self, features, labels):
            trained_rows.append({int(value) for value in features[:, 0]})
            self._classes = np.asarray(sorted(set(labels)))

        def get_classes(self):
            return self._classes

        def predict_proba(self, features):
            return np.full(
                (len(features), len(self._classes)),
                1.0 / len(self._classes),
            )

    probabilities, classes = cross_fitted_probabilities(
        np.column_stack((np.arange(4, dtype=float), np.arange(4, dtype=float))),
        ["a", "a", "b", "b"],
        FakeClassifier,
        folds=2,
        seed=42,
    )

    assert classes == ("a", "b")
    assert probabilities.shape == (4, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert len(trained_rows) == 2
    assert all(len(rows) == 2 for rows in trained_rows)
    assert set.union(*trained_rows) == {0, 1, 2, 3}
    assert set.intersection(*trained_rows) == set()
