"""Tests for the analysis-only Case 2 isolation diagnostic."""

from __future__ import annotations

import json

import pandas as pd

from scripts.analysis.case2_isolation import (
    compare_condition_pair,
    eligible_parents,
    is_case2_belief,
)
from src.models.ds_mass_function import DSMassFunction


def _engine() -> DSMassFunction:
    return DSMassFunction.for_hierarchy(
        {
            "Card Issues": ["card_arrival", "card_activation", "card_expiry"],
            "card_arrival": [],
            "card_activation": [],
            "card_expiry": [],
            "Money Transfer": ["mt_in", "mt_out"],
            "mt_in": [],
            "mt_out": [],
        }
    )


def _thresholds(engine: DSMassFunction) -> dict[str, dict[str, float]]:
    values = {node: {"threshold": 0.35} for node in engine.leaves}
    values.update({node: {"threshold": 0.45} for node in eligible_parents(engine)})
    return values


def _trace(*beliefs: dict[str, float]) -> str:
    return json.dumps(
        [{"turn": index, "belief": belief} for index, belief in enumerate(beliefs)]
    )


def test_case2_guard_keeps_forest_roots_and_excludes_universal_root() -> None:
    engine = _engine()
    assert set(eligible_parents(engine)) == {"Card Issues", "Money Transfer"}

    rooted = dict(engine.hierarchy, ROOT=["Card Issues", "Money Transfer"])
    rooted_engine = DSMassFunction.for_hierarchy(rooted)
    assert "ROOT" not in eligible_parents(rooted_engine)
    assert "Card Issues" in eligible_parents(rooted_engine)


def test_leaf_confidence_takes_priority_over_parent_confidence() -> None:
    engine = _engine()
    thresholds = _thresholds(engine)
    parent_only = {
        "card_arrival": 0.18,
        "card_activation": 0.17,
        "card_expiry": 0.15,
        "Card Issues": 0.50,
    }
    assert is_case2_belief(parent_only, engine, thresholds)
    assert not is_case2_belief(dict(parent_only, card_arrival=0.36), engine, thresholds)


def test_comparison_separates_initial_and_later_case2_opportunities(tmp_path) -> None:
    engine = _engine()
    thresholds = _thresholds(engine)
    case2 = {
        "card_arrival": 0.18,
        "card_activation": 0.17,
        "card_expiry": 0.15,
        "mt_in": 0.30,
        "mt_out": 0.20,
        "Card Issues": 0.50,
        "Money Transfer": 0.50,
    }
    case3 = {
        "card_arrival": 0.10,
        "card_activation": 0.08,
        "card_expiry": 0.06,
        "mt_in": 0.20,
        "mt_out": 0.16,
        "Card Issues": 0.24,
        "Money Transfer": 0.36,
    }
    committed = dict(case2, card_arrival=0.60, **{"Card Issues": 0.90})

    common = {
        "query": ["initial", "later", "never"],
        "true_intent": ["card_arrival", "card_activation", "card_expiry"],
        "confidence": [0.0, 0.0, 0.0],
    }
    leaf = pd.DataFrame(
        {
            "row_id": [1, 2, 3],
            **common,
            "predicted_intent": [None, None, None],
            "correct": [False, False, False],
            "status": ["unresolved", "unresolved", "unresolved"],
            "turns": [1, 2, 1],
            "belief_trace": [
                _trace(case2, case3),
                _trace(case3, case2, committed),
                _trace(case3, case3),
            ],
        }
    )
    all_nodes = pd.DataFrame(
        {
            "row_id": [1, 2, 3],
            **common,
            "predicted_intent": ["card_arrival", "card_activation", None],
            "correct": [True, True, False],
            "status": ["committed", "committed", "unresolved"],
            "turns": [1, 2, 1],
            "belief_trace": [
                _trace(case2, committed),
                _trace(case3, case2, committed),
                _trace(case3, case3),
            ],
        }
    )
    leaf_path = tmp_path / "leaf.csv"
    all_path = tmp_path / "all.csv"
    leaf.to_csv(leaf_path, index=False)
    all_nodes.to_csv(all_path, index=False)

    result = compare_condition_pair(leaf_path, all_path, thresholds, engine)

    assert result["initial_eligible_n"] == 1
    assert result["ever_eligible_n"] == 2
    assert result["later_only_eligible_n"] == 1
    assert result["never_eligible_n"] == 1
    assert result["never_eligible_changed"] == 0
    assert result["delta_final_accuracy"] == 1.0
    assert result["delta_abstention_rate"] == -1.0
