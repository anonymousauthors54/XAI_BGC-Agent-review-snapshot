"""Deterministic data partitioning for research experiments."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StratifiedPartition:
    """Disjoint fitting and calibration row indices."""

    fit_indices: tuple[int, ...]
    calibration_indices: tuple[int, ...]
    calibration_missing_labels: tuple[str, ...]


def stratified_partition(
    labels: Sequence[str],
    *,
    calibration_fraction: float,
    seed: int,
) -> StratifiedPartition:
    """Split each class while retaining at least one fitting example.

    Classes represented by one row stay in the fitting partition and are
    explicitly reported as unavailable for calibration.
    """
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be between zero and one")
    if not labels:
        raise ValueError("labels must not be empty")

    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        grouped[str(label)].append(index)

    random = np.random.default_rng(seed)
    fit: list[int] = []
    calibration: list[int] = []
    missing: list[str] = []
    for label in sorted(grouped):
        indices = np.asarray(grouped[label], dtype=int)
        random.shuffle(indices)
        if len(indices) == 1:
            fit.extend(indices.tolist())
            missing.append(label)
            continue
        calibration_size = round(len(indices) * calibration_fraction)
        calibration_size = max(1, min(len(indices) - 1, calibration_size))
        calibration.extend(indices[:calibration_size].tolist())
        fit.extend(indices[calibration_size:].tolist())

    return StratifiedPartition(
        fit_indices=tuple(sorted(fit)),
        calibration_indices=tuple(sorted(calibration)),
        calibration_missing_labels=tuple(missing),
    )


def balanced_limit_indices(
    labels: Sequence[str],
    limit: int | None,
    *,
    seed: int,
) -> tuple[int, ...]:
    """Choose up to ``limit`` rows round-robin across shuffled classes."""
    if limit is None or limit >= len(labels):
        return tuple(range(len(labels)))
    if limit <= 0:
        raise ValueError("limit must be positive")

    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        grouped[str(label)].append(index)
    if limit < len(grouped):
        raise ValueError(
            f"limit={limit} is smaller than the {len(grouped)} represented classes"
        )

    random = np.random.default_rng(seed)
    queues: dict[str, list[int]] = {}
    for label, indices in grouped.items():
        shuffled = np.asarray(indices, dtype=int)
        random.shuffle(shuffled)
        queues[label] = shuffled.tolist()

    selected: list[int] = []
    labels_in_order = sorted(queues)
    while len(selected) < limit:
        made_progress = False
        for label in labels_in_order:
            if queues[label] and len(selected) < limit:
                selected.append(queues[label].pop())
                made_progress = True
        if not made_progress:
            break
    return tuple(sorted(selected))


def coverage_safe_limit(
    labels: Sequence[str],
    requested: int | None,
    *,
    minimum_per_class: int,
) -> int | None:
    """Keep a subset small without silently removing represented classes."""
    if requested is None:
        return None
    if minimum_per_class <= 0:
        raise ValueError("minimum_per_class must be positive")
    represented_classes = len(set(labels))
    return min(
        len(labels),
        max(requested, represented_classes * minimum_per_class),
    )
