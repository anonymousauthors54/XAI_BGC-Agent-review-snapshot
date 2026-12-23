"""Test read-only recovery of saved simulated-user dialogue telemetry."""

from __future__ import annotations

import csv
import json

import pytest

from scripts.analysis.recover_dialogue_logs import recover_dialogues


def _trace(*beliefs: dict[str, float]) -> str:
    return json.dumps(
        [{"turn": index, "belief": belief} for index, belief in enumerate(beliefs)]
    )


def _write_predictions(path) -> None:
    path.parent.mkdir(parents=True)
    fields = [
        "row_id",
        "query",
        "true_intent",
        "predicted_intent",
        "correct",
        "status",
        "turns",
        "option_sets",
        "responses",
        "scopes",
        "conflicts",
        "belief_trace",
    ]
    rows = [
        {
            "row_id": 1,
            "query": "cash query",
            "true_intent": "cash_withdrawal",
            "predicted_intent": "cash_withdrawal",
            "correct": True,
            "status": "committed",
            "turns": 1,
            "option_sets": json.dumps([["cash_withdrawal", "card_payment"]]),
            "responses": json.dumps(["cash withdrawal"]),
            "scopes": json.dumps(["cash"]),
            "conflicts": json.dumps([0.2]),
            "belief_trace": _trace(
                {"cash_withdrawal": 0.3, "card_payment": 0.2},
                {"cash_withdrawal": 0.8, "card_payment": 0.1},
            ),
        },
        {
            "row_id": 2,
            "query": "card query",
            "true_intent": "card_payment",
            "predicted_intent": "",
            "correct": False,
            "status": "unresolved",
            "turns": 1,
            "option_sets": json.dumps([["cash_withdrawal", "card_payment"]]),
            "responses": json.dumps(["I need help please"]),
            "scopes": json.dumps(["cash"]),
            "conflicts": json.dumps([0.6]),
            "belief_trace": _trace(
                {"cash_withdrawal": 0.2, "card_payment": 0.3},
                {"cash_withdrawal": 0.3, "card_payment": 0.4},
            ),
        },
        {
            "row_id": 3,
            "query": "easy query",
            "true_intent": "card_payment",
            "predicted_intent": "card_payment",
            "correct": True,
            "status": "committed",
            "turns": 0,
            "option_sets": "[]",
            "responses": "[]",
            "scopes": "[]",
            "conflicts": "[]",
            "belief_trace": _trace({"cash_withdrawal": 0.1, "card_payment": 0.9}),
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_recovery_exports_semantic_events_and_conservative_diagnostics(
    tmp_path,
) -> None:
    input_root = tmp_path / "source"
    prediction_path = (
        input_root
        / "sample"
        / "logistic"
        / "seed-00042"
        / "bgc_k5"
        / "hierarchy--hcd--leaf_only--full"
        / "predictions.csv"
    )
    _write_predictions(prediction_path)

    output_dir = tmp_path / "recovered"
    summaries = recover_dialogues(
        input_root,
        output_dir,
        condition_contains="hierarchy--hcd--leaf_only",
    )

    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["rows"] == 3
    assert summary["dialogue_rows"] == 2
    assert summary["turn_events"] == 2
    assert summary["unique_option_match_events"] == 1
    assert summary["unique_option_match_rate"] == pytest.approx(0.5)
    assert summary["matched_true_intent_rate_when_offered"] == pytest.approx(0.5)
    assert summary["belief_raised_for_matched_option_rate"] == pytest.approx(1.0)
    assert summary["belief_raised_for_true_intent_rate"] == pytest.approx(1.0)

    with (output_dir / "dialogue_events.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        events = list(csv.DictReader(stream))
    assert len(events) == 2
    assert events[0]["simulated_response"] == "cash withdrawal"
    assert events[0]["response_option_match"] == "cash_withdrawal"
    assert (
        events[0]["question_text_status"] == "not_persisted_scope_and_options_recovered"
    )
    assert events[1]["response_option_match_state"] == "unmatched_or_ambiguous"
    assert (output_dir / "RECOVERY_NOTES.md").is_file()


def test_recovery_accepts_human_friendly_seed_selector(tmp_path) -> None:
    input_root = tmp_path / "source"
    prediction_path = (
        input_root
        / "sample"
        / "logistic"
        / "seed-00042"
        / "bgc_k5"
        / "hierarchy--hcd--leaf_only--full"
        / "predictions.csv"
    )
    _write_predictions(prediction_path)

    summaries = recover_dialogues(
        input_root,
        tmp_path / "recovered",
        condition_contains="hierarchy--hcd--leaf_only",
        seeds=("42",),
    )

    assert len(summaries) == 1
    assert summaries[0]["seed"] == "seed-00042"
