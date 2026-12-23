"""Test offline forced-commit derivation without changing canonical results."""

from __future__ import annotations

import json

import pandas as pd

from scripts.analysis.derive_forced_commit import (
    derive_frame,
    validate_canonical_rows,
)


def _trace(*beliefs: dict[str, float]) -> str:
    return json.dumps(
        [{"turn": index, "belief": belief} for index, belief in enumerate(beliefs)]
    )


def test_forced_commit_changes_only_budget_exhausted_rows() -> None:
    frame = pd.DataFrame(
        [
            {
                "row_id": 1,
                "true_intent": "cash",
                "predicted_intent": "cash",
                "status": "committed",
                "confidence": 0.8,
                "turns": 0,
                "belief_trace": _trace({"cash": 0.8, "card": 0.2}),
                "correct": True,
            },
            {
                "row_id": 2,
                "true_intent": "card",
                "predicted_intent": None,
                "status": "unresolved",
                "confidence": 0.0,
                "turns": 5,
                "belief_trace": _trace(
                    {"cash": 0.6, "card": 0.4},
                    {"cash": 0.55, "card": 0.45},
                ),
                "correct": False,
            },
        ]
    )
    derived, metrics = derive_frame(
        frame,
        thresholds={"cash": 0.5, "card": 0.5},
        leaves=("cash", "card"),
        turn_budget=5,
    )

    assert derived.loc[0, "status"] == "committed"
    assert derived.loc[0, "predicted_intent"] == "cash"
    assert derived.loc[1, "status"] == "forced_commit"
    assert derived.loc[1, "predicted_intent"] == "cash"
    assert derived.loc[1, "fallback_reason"] == "turn_budget_exhausted"
    assert derived.loc[1, "forced_commit_rule"] == "final_leaf_belief_argmax"
    assert metrics["forced_commit_rows"] == 1


def test_canonical_invariants_are_checked_before_derivation() -> None:
    frame = pd.DataFrame(
        [
            {
                "row_id": 1,
                "predicted_intent": "cash",
                "status": "committed",
                "confidence": 0.8,
                "belief_trace": _trace({"cash": 0.8, "card": 0.2}),
            }
        ]
    )
    counts = validate_canonical_rows(
        frame, {"cash": 0.5, "card": 0.5}, ("cash", "card")
    )
    assert counts["committed_rows"] == 1
    assert not any(value for key, value in counts.items() if key.endswith("failures"))
