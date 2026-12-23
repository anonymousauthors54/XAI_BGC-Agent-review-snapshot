"""Test deterministic sampling and disjoint calibration partitions."""

from src.experiments.data import (
    balanced_limit_indices,
    coverage_safe_limit,
    stratified_partition,
)


def test_stratified_partition_is_disjoint_and_retains_fit_examples():
    labels = ["a"] * 5 + ["b"] * 3 + ["singleton"]
    partition = stratified_partition(
        labels,
        calibration_fraction=0.2,
        seed=42,
    )

    assert set(partition.fit_indices).isdisjoint(partition.calibration_indices)
    assert set(partition.fit_indices).union(partition.calibration_indices) == set(
        range(len(labels))
    )
    assert "singleton" in partition.calibration_missing_labels
    assert labels.index("singleton") in partition.fit_indices


def test_balanced_limit_includes_each_class():
    labels = ["a"] * 10 + ["b"] * 2 + ["c"] * 5
    selected = balanced_limit_indices(labels, 6, seed=7)

    assert len(selected) == 6
    assert {labels[index] for index in selected} == {"a", "b", "c"}


def test_smoke_limit_expands_to_represent_every_class():
    labels = [f"class-{index}" for index in range(150)]

    assert (
        coverage_safe_limit(
            labels,
            100,
            minimum_per_class=1,
        )
        == 150
    )
    assert (
        coverage_safe_limit(
            labels,
            100,
            minimum_per_class=2,
        )
        == 150
    )
