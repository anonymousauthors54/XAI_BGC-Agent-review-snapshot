"""Leakage-free calibration of hierarchy-node commitment thresholds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from src.models.ds_mass_function import DSMassFunction


@dataclass(frozen=True)
class CalibratedThreshold:
    """One node threshold with calibration diagnostics."""

    threshold: float
    f1: float | None
    positive_support: int
    calibration_rows: int
    objective: str = "binary_f1"


def calibrate_node_thresholds(
    probabilities: np.ndarray,
    classes: Sequence[str],
    true_labels: Sequence[str],
    hierarchy: DSMassFunction,
    *,
    grid_size: int = 101,
    minimum_threshold: float = 0.01,
    objective: str = "binary_f1",
    tie_break: str = "higher",
) -> dict[str, CalibratedThreshold]:
    """Fit per-node thresholds on a held-out calibration partition only."""
    scores = np.asarray(probabilities, dtype=float)
    class_names = tuple(str(value) for value in classes)
    labels = np.asarray(tuple(str(value) for value in true_labels))
    if scores.ndim != 2 or scores.shape != (len(labels), len(class_names)):
        raise ValueError("probabilities must have shape (rows, classes)")
    if grid_size < 2:
        raise ValueError("grid_size must be at least two")
    if not 0.0 <= minimum_threshold <= 1.0:
        raise ValueError("minimum_threshold must be in [0, 1]")
    if objective not in {"binary_f1", "weighted_f1"}:
        raise ValueError("objective must be 'binary_f1' or 'weighted_f1'")
    if tie_break not in {"higher", "first"}:
        raise ValueError("tie_break must be 'higher' or 'first'")

    class_index = {label: index for index, label in enumerate(class_names)}
    # Compatibility runs may intentionally include zero in the search grid to
    # reproduce the predecessor protocol.  Evaluation-safe runs should use a
    # positive minimum because ``belief >= 0`` makes every zero-belief leaf
    # pass the commitment gate.
    grid = np.linspace(minimum_threshold, 1.0, grid_size)
    calibrated: dict[str, CalibratedThreshold] = {}
    for node in hierarchy.children:
        descendant_leaves = set(hierarchy.leaf_descendants(node))
        represented = sorted(descendant_leaves.intersection(class_index))
        node_scores = np.zeros(len(labels), dtype=float)
        if represented:
            columns = [class_index[label] for label in represented]
            node_scores = scores[:, columns].sum(axis=1)
        truth = np.isin(labels, tuple(descendant_leaves)).astype(int)
        support = int(truth.sum())
        if support == 0:
            calibrated[node] = CalibratedThreshold(
                threshold=1.0,
                f1=None,
                positive_support=0,
                calibration_rows=len(labels),
            )
            continue

        best_threshold = 1.0
        best_f1 = -1.0
        for threshold in grid:
            predicted = (node_scores >= threshold).astype(int)
            average = "binary" if objective == "binary_f1" else "weighted"
            score = float(f1_score(truth, predicted, average=average, zero_division=0))
            if score > best_f1 or (
                tie_break == "higher"
                and np.isclose(score, best_f1)
                and threshold > best_threshold
            ):
                best_f1 = score
                best_threshold = float(threshold)
        calibrated[node] = CalibratedThreshold(
            threshold=best_threshold,
            f1=best_f1,
            positive_support=support,
            calibration_rows=len(labels),
            objective=objective,
        )
    return calibrated


def cross_fitted_probabilities(
    embeddings: np.ndarray,
    labels: Sequence[str],
    classifier_factory: Callable[[], Any],
    *,
    folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return one out-of-fold probability vector for every training row.

    The final classifier is not trained here. Each row is predicted by a model
    that did not train on that row, allowing thresholds to be fitted without
    test leakage while the final B1 model can still use all training data.
    Rare classes may be absent from an individual fold's training subset; their
    probability column is then aligned to zero for that fold and the condition
    is recorded by the resulting threshold support.
    """
    features = np.asarray(embeddings)
    label_array = np.asarray(tuple(str(value) for value in labels))
    if features.ndim != 2 or len(features) != len(label_array):
        raise ValueError("embeddings and labels must describe the same rows")
    if len(label_array) == 0:
        raise ValueError("embeddings and labels must not be empty")
    if folds < 2 or folds > len(label_array):
        raise ValueError("folds must be between two and the number of rows")

    class_names = tuple(sorted(set(label_array)))
    class_index = {label: index for index, label in enumerate(class_names)}
    fold_ids = np.empty(len(label_array), dtype=int)
    random = np.random.default_rng(seed)
    for label in class_names:
        indices = np.flatnonzero(label_array == label)
        random.shuffle(indices)
        fold_ids[indices] = np.arange(len(indices)) % folds

    out = np.zeros((len(label_array), len(class_names)), dtype=float)
    for fold in range(folds):
        held_out = np.flatnonzero(fold_ids == fold)
        fit_indices = np.flatnonzero(fold_ids != fold)
        if not len(held_out) or not len(fit_indices):
            continue
        model = classifier_factory()
        model.train(features[fit_indices], label_array[fit_indices])
        model_classes = tuple(str(value) for value in model.get_classes())
        probabilities = np.asarray(
            model.predict_proba(features[held_out]),
            dtype=float,
        )
        if probabilities.shape != (len(held_out), len(model_classes)):
            raise ValueError("classifier returned incompatible probability shape")
        for column, label in enumerate(model_classes):
            if label not in class_index:
                raise ValueError(f"Cross-fit model returned unknown class: {label}")
            out[held_out, class_index[label]] = probabilities[:, column]
    return out, class_names


def validate_leaf_thresholds(
    thresholds: dict[str, float],
    leaf_nodes: Sequence[str],
    *,
    minimum_threshold: float = 0.0,
    allow_zero: bool = False,
    allow_non_committing_cell: bool = False,
) -> None:
    """Reject incomplete or non-operational leaf threshold artifacts."""
    expected = {str(node) for node in leaf_nodes}
    actual = {str(node) for node in thresholds}
    missing = sorted(expected - actual)
    if missing:
        raise ValueError(
            "Threshold artifact is missing leaf nodes: " + ", ".join(missing[:10])
        )
    invalid: list[tuple[str, object]] = []
    for node, value in thresholds.items():
        if node not in expected:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            invalid.append((node, value))
            continue
        invalid_floor = numeric < minimum_threshold or (
            numeric == 0.0 and not allow_zero
        )
        if not np.isfinite(numeric) or invalid_floor:
            invalid.append((node, numeric))
    if invalid:
        preview = ", ".join(f"{node}={value:g}" for node, value in invalid[:10])
        raise ValueError(
            "Threshold artifact contains leaf thresholds below the operational floor: "
            + preview
        )
    if not allow_non_committing_cell:
        # Two zero thresholds make at least two leaves pass on every row,
        # making the exactly-one-leaf commitment rule structurally impossible.
        zero_leaves = sorted(
            node
            for node, value in thresholds.items()
            if node in expected and float(value) == 0.0
        )
        if len(zero_leaves) >= 2:
            raise ValueError(
                f"{len(zero_leaves)} leaf thresholds are zero, so the commitment "
                "gate can never select exactly one leaf: " + ", ".join(zero_leaves[:10])
            )


def serialize_thresholds(
    thresholds: dict[str, CalibratedThreshold],
) -> dict[str, dict[str, object]]:
    """Convert calibrated threshold records into JSON-ready mappings."""
    return {node: asdict(record) for node, record in thresholds.items()}
