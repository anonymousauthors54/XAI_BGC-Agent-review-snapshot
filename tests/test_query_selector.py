"""Test reproducible cross-arm troublesome-query selection."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.utils.query_selector import V4TroublesomeQuerySelector


def _run(predictions: list[str], *, flip: bool = False) -> pd.DataFrame:
    truth = ["a", "b", "c"]
    return pd.DataFrame(
        {
            "row_id": [0, 1, 2],
            "query": ["zero", "one", "two"],
            "true_intent": truth,
            "predicted_intent": predictions,
            "confidence": [0.9, 0.4, 0.8],
            "correct": [left == right for left, right in zip(predictions, truth)],
            "status": ["committed", "committed", "unresolved" if flip else "committed"],
            "turns": [0, 2, 1],
            "asked": [False, True, True],
            "conflicts": ["[]", json.dumps([0.7]), "[]"],
            "total_conflict": [False, False, flip],
        }
    )


def test_aggregates_model_runs_to_one_row_per_query() -> None:
    selector = V4TroublesomeQuerySelector()
    diagnostics = selector.aggregate_dataset(
        "demo",
        [("run-a", _run(["a", "x", "c"])), ("run-b", _run(["a", "b", "x"], flip=True))],
    )

    assert len(diagnostics) == 3
    row_one = diagnostics.set_index("row_id").loc[1]
    assert row_one["error_rate"] == pytest.approx(0.5)
    assert row_one["clarification_rate"] == pytest.approx(1.0)
    assert row_one["prediction_count"] == 2
    assert set(json.loads(row_one["trouble_reasons"])) >= {
        "majority_incorrect",
        "prediction_disagreement",
        "frequent_clarification",
        "low_confidence",
        "high_conflict",
    }


def test_equal_dataset_quota_is_deterministic() -> None:
    selector = V4TroublesomeQuerySelector()
    runs = [
        ("run-a", _run(["a", "x", "c"])),
        ("run-b", _run(["a", "b", "x"], flip=True)),
    ]
    selected, diagnostics = selector.select_all_datasets(
        {"first": runs, "second": runs}, queries_per_dataset=2
    )

    assert selected.groupby("dataset").size().to_dict() == {"first": 2, "second": 2}
    assert selected.groupby("dataset")["selection_rank"].apply(list).to_dict() == {
        "first": [1, 2],
        "second": [1, 2],
    }
    assert len(diagnostics) == 6


def test_rejects_misaligned_full_run_rows() -> None:
    selector = V4TroublesomeQuerySelector()
    misaligned = _run(["a", "b", "c"]).iloc[:2]

    with pytest.raises(ValueError, match="does not align"):
        selector.aggregate_dataset(
            "demo", [("complete", _run(["a", "b", "c"])), ("short", misaligned)]
        )


def test_accepts_noninteractive_model_rows_without_confidence_or_turns() -> None:
    frame = _run(["a", "b", "c"])[
        ["row_id", "query", "true_intent", "predicted_intent", "correct"]
    ]

    diagnostics = V4TroublesomeQuerySelector().aggregate_dataset(
        "demo", [("b1", frame)]
    )

    assert diagnostics.loc[0, "clarification_rate"] == 0.0
    assert diagnostics.loc[0, "mean_turns"] == 0.0
