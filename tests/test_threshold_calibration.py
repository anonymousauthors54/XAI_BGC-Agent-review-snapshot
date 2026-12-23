"""Test leakage-safe threshold calibration on held-out rows."""

import numpy as np

from src.experiments.calibration import calibrate_node_thresholds
from src.models.ds_mass_function import DSMassFunction


def test_thresholds_are_fit_from_supplied_calibration_rows():
    hierarchy = DSMassFunction.for_hierarchy({"root": ["a", "b"], "a": [], "b": []})
    probabilities = np.asarray(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ]
    )
    thresholds = calibrate_node_thresholds(
        probabilities,
        ["a", "b"],
        ["a", "a", "b", "b"],
        hierarchy,
    )

    assert thresholds["a"].positive_support == 2
    assert thresholds["a"].f1 == 1.0
    assert thresholds["b"].f1 == 1.0
    assert thresholds["root"].threshold == 1.0
