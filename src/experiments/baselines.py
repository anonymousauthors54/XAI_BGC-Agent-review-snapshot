"""Shared, testable decision primitives for B2--B4 baselines."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np


def lac_calibration_quantile(
    probabilities: np.ndarray,
    classes: Sequence[str],
    true_labels: Sequence[str],
    *,
    alpha: float,
) -> float:
    """Calibrate the split-conformal LAC score ``1 - p(y_true | x)``."""
    matrix = _probability_matrix(probabilities, len(classes))
    if len(matrix) != len(true_labels):
        raise ValueError("Calibration probabilities and labels must align")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    class_index = {str(label): index for index, label in enumerate(classes)}
    try:
        indices = np.asarray([class_index[str(label)] for label in true_labels])
    except KeyError as error:
        raise ValueError(
            f"Calibration label is absent from classes: {error}"
        ) from error
    scores = 1.0 - matrix[np.arange(len(matrix)), indices]
    finite_sample_level = np.ceil((len(scores) + 1) * (1.0 - alpha)) / len(scores)
    return float(np.quantile(scores, min(1.0, finite_sample_level), method="higher"))


def lac_prediction_sets(
    probabilities: np.ndarray,
    classes: Sequence[str],
    *,
    calibration_quantile: float,
) -> tuple[tuple[str, ...], ...]:
    """Construct LAC prediction sets in descending probability order."""
    matrix = _probability_matrix(probabilities, len(classes))
    if not 0.0 <= calibration_quantile <= 1.0:
        raise ValueError("calibration_quantile must lie in [0, 1]")
    labels = np.asarray(tuple(str(label) for label in classes), dtype=object)
    cutoff = 1.0 - calibration_quantile
    sets: list[tuple[str, ...]] = []
    for row in matrix:
        selected = np.flatnonzero(row >= cutoff)
        selected = selected[np.argsort(-row[selected], kind="stable")]
        sets.append(tuple(str(label) for label in labels[selected]))
    return tuple(sets)


def top_k_prediction_sets(
    probabilities: np.ndarray,
    classes: Sequence[str],
    *,
    k: int,
) -> tuple[tuple[str, ...], ...]:
    """Return deterministic top-k label menus for B3."""
    matrix = _probability_matrix(probabilities, len(classes))
    if k <= 0 or k > len(classes):
        raise ValueError("k must be in [1, number of classes]")
    labels = np.asarray(tuple(str(label) for label in classes), dtype=object)
    order = np.argsort(-matrix, axis=1, kind="stable")[:, :k]
    return tuple(tuple(str(label) for label in labels[row]) for row in order)


def coverage_matched_threshold(
    calibration_confidences: Iterable[float],
    *,
    target_coverage: float,
) -> float:
    """Choose a calibration-only max-probability threshold for B2."""
    values = np.asarray(tuple(calibration_confidences), dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("calibration_confidences must be non-empty and finite")
    if not 0.0 <= target_coverage <= 1.0:
        raise ValueError("target_coverage must lie in [0, 1]")
    if target_coverage == 0.0:
        # Represent "abstain on every example" by moving one floating-point
        # step above the largest observed calibration confidence.
        return float(np.nextafter(values.max(), np.inf))
    return float(np.quantile(values, 1.0 - target_coverage, method="lower"))


def selective_predictions(
    probabilities: np.ndarray,
    classes: Sequence[str],
    *,
    threshold: float,
) -> tuple[str | None, ...]:
    """Return argmax labels above threshold and abstain elsewhere."""
    matrix = _probability_matrix(probabilities, len(classes))
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("threshold must be finite and non-negative")
    labels = tuple(str(label) for label in classes)
    results: list[str | None] = []
    for row in matrix:
        index = int(np.argmax(row))
        results.append(labels[index] if float(row[index]) >= threshold else None)
    return tuple(results)


def candidate_set_metrics(
    true_labels: Sequence[str],
    candidate_sets: Sequence[Sequence[str]],
) -> dict[str, float | int]:
    """Measure coverage and size independently from final-label accuracy."""
    if not true_labels or len(true_labels) != len(candidate_sets):
        raise ValueError("Labels and candidate sets must align and be non-empty")
    sizes = np.asarray([len(values) for values in candidate_sets], dtype=int)
    covered = np.asarray(
        [
            str(label) in set(values)
            for label, values in zip(true_labels, candidate_sets)
        ]
    )
    return {
        "set_coverage": float(covered.mean()),
        "average_set_size": float(sizes.mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "empty_set_rate": float((sizes == 0).mean()),
        "empty_set_n": int((sizes == 0).sum()),
    }


def select_alpha_by_accuracy(scores: Mapping[float, float]) -> float:
    """Select maximum calibration accuracy, preferring smaller alpha on ties."""
    if not scores:
        raise ValueError("At least one alpha score is required")
    validated: list[tuple[float, float]] = []
    for raw_alpha, raw_score in scores.items():
        alpha = float(raw_alpha)
        score = float(raw_score)
        if not 0.0 < alpha < 1.0:
            raise ValueError("Candidate alphas must lie strictly between zero and one")
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("Alpha scores must be finite and lie in [0, 1]")
        validated.append((alpha, score))
    return min(validated, key=lambda item: (-item[1], item[0]))[0]


def _probability_matrix(probabilities: np.ndarray, classes: int) -> np.ndarray:
    matrix = np.asarray(probabilities, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != classes or not len(matrix):
        raise ValueError("Probabilities must be a non-empty rows-by-classes matrix")
    if not np.isfinite(matrix).all() or (matrix < 0.0).any() or (matrix > 1.0).any():
        raise ValueError("Probabilities must be finite and lie in [0, 1]")
    return matrix
