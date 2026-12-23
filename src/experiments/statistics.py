"""Paired statistical tests for research benchmark comparisons."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class PairedDifference:
    """Observed paired mean difference and percentile interval."""

    difference: float
    lower: float
    upper: float
    confidence_level: float
    bootstrap_samples: int


@dataclass(frozen=True)
class McNemarResult:
    """Exact McNemar result for paired binary outcomes."""

    a_only_correct: int
    b_only_correct: int
    discordant: int
    p_value: float


def _paired_arrays(
    values_a: Iterable[float],
    values_b: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(tuple(values_a), dtype=float)
    right = np.asarray(tuple(values_b), dtype=float)
    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("Paired values must be one-dimensional")
    if len(left) == 0 or len(left) != len(right):
        raise ValueError("Paired values must have the same non-zero length")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Paired values must be finite")
    return left, right


def paired_bootstrap_difference(
    values_a: Iterable[float],
    values_b: Iterable[float],
    *,
    n_bootstrap: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> PairedDifference:
    """Bootstrap the paired mean difference using shared resample indices."""
    left, right = _paired_arrays(values_a, values_b)
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one")

    paired_delta = left - right
    random = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_bootstrap, dtype=float)
    batch_size = min(256, n_bootstrap)
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        indices = random.integers(
            0,
            len(paired_delta),
            size=(stop - start, len(paired_delta)),
        )
        bootstrap_means[start:stop] = paired_delta[indices].mean(axis=1)
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(bootstrap_means, (tail, 1.0 - tail))
    return PairedDifference(
        difference=float(paired_delta.mean()),
        lower=float(lower),
        upper=float(upper),
        confidence_level=confidence_level,
        bootstrap_samples=n_bootstrap,
    )


def mcnemar_exact(
    correct_a: Iterable[int | bool],
    correct_b: Iterable[int | bool],
) -> McNemarResult:
    """Run the two-sided exact McNemar/binomial test."""
    left, right = _paired_arrays(correct_a, correct_b)
    if not np.isin(left, (0.0, 1.0)).all() or not np.isin(right, (0.0, 1.0)).all():
        raise ValueError("McNemar outcomes must be binary")
    a_only = int(np.sum((left == 1.0) & (right == 0.0)))
    b_only = int(np.sum((left == 0.0) & (right == 1.0)))
    discordant = a_only + b_only
    p_value = 1.0
    if discordant:
        p_value = float(binomtest(min(a_only, b_only), discordant, 0.5).pvalue)
    return McNemarResult(a_only, b_only, discordant, p_value)


def holm_bonferroni(p_values: Iterable[float]) -> tuple[float, ...]:
    """Return Holm-adjusted p-values in their original order."""
    values = np.asarray(tuple(p_values), dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("p_values must be a non-empty one-dimensional sequence")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("p-values must lie in [0, 1]")

    order = np.argsort(values)
    adjusted_sorted = np.empty(len(values), dtype=float)
    running_max = 0.0
    for rank, original_index in enumerate(order):
        candidate = min(1.0, (len(values) - rank) * values[original_index])
        running_max = max(running_max, candidate)
        adjusted_sorted[rank] = running_max

    adjusted = np.empty(len(values), dtype=float)
    for rank, original_index in enumerate(order):
        adjusted[original_index] = adjusted_sorted[rank]
    return tuple(float(value) for value in adjusted)
