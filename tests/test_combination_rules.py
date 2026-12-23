"""Behavioral checks for the corrected combination-rule registry."""

import pytest

from src.hybrid.combination import COMBINATION_RULES, create_combiner
from src.models.ds_mass_function import DSMassFunction


@pytest.fixture
def hierarchy():
    return DSMassFunction.for_hierarchy(
        {"cards": ["arrival", "expiry"], "arrival": [], "expiry": []}
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("hcd", {"arrival": 0.12 / 0.44, "expiry": 0.32 / 0.44}),
        ("flat_dempster", {"arrival": 0.12 / 0.44, "expiry": 0.32 / 0.44}),
        ("hier_dempster", {"arrival": 0.12 / 0.44, "expiry": 0.32 / 0.44}),
        ("lca", {"arrival": 0.12, "expiry": 0.32, "cards": 0.56}),
        ("dubois_prade", {"arrival": 0.12, "expiry": 0.32, "cards": 0.56}),
        ("yager", {"arrival": 0.12, "expiry": 0.32, "Uncertainty": 0.56}),
        ("linear_pool", {"arrival": 0.4, "expiry": 0.6}),
        ("replace_reply", {"arrival": 0.2, "expiry": 0.8}),
        ("no_update", {"arrival": 0.6, "expiry": 0.4}),
        ("pcr5", {"arrival": 0.35238095238095235, "expiry": 0.6476190476190476}),
        ("murphy", {"arrival": 0.16 / 0.52, "expiry": 0.36 / 0.52}),
        (
            "discounted_dempster",
            {"arrival": 0.391304347826087, "expiry": 0.6086956521739131},
        ),
    ],
)
def test_combination_rules_on_shared_example(hierarchy, name, expected):
    result = create_combiner(name).combine(
        {"arrival": 0.6, "expiry": 0.4},
        {"arrival": 0.2, "expiry": 0.8},
        hierarchy,
    )
    assert result.mass == pytest.approx(expected)
    assert sum(result.mass.values()) == pytest.approx(1.0)


def test_registered_rules_keep_existing_controls():
    assert {"hcd", "smets", "no_update", "replace_reply"} <= set(COMBINATION_RULES)


def test_total_conflict_preserves_canonical_and_corrected_semantics(hierarchy):
    left, right = {"arrival": 1.0}, {"expiry": 1.0}
    canonical = create_combiner("hcd").combine(left, right, hierarchy)
    corrected = create_combiner("hier_dempster").combine(left, right, hierarchy)
    assert canonical.total_conflict and canonical.mass == {}
    assert corrected.total_conflict and corrected.mass == left


def test_uncertainty_is_identity_for_corrected_hierarchical_rule(hierarchy):
    result = create_combiner("hier_dempster").combine(
        {"arrival": 0.7, "expiry": 0.3}, {"Uncertainty": 1.0}, hierarchy
    )
    assert result.mass == pytest.approx({"arrival": 0.7, "expiry": 0.3})
    assert result.conflict == pytest.approx(0.0)


def test_smets_preserves_empty_set_on_subsequent_update(hierarchy):
    combiner = create_combiner("smets")
    first = combiner.combine({"arrival": 1.0}, {"expiry": 1.0}, hierarchy)
    second = combiner.combine(first.mass, {"arrival": 1.0}, hierarchy)
    assert first.mass == {"__empty_set__": pytest.approx(1.0)}
    assert second.mass == {"__empty_set__": pytest.approx(1.0)}
