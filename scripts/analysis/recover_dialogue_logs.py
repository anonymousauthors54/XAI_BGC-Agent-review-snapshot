#!/usr/bin/env python3
"""Recover inspectable simulated-user dialogue events from saved BGC runs.

The experiment runner saves structured turn telemetry in each BGC
``predictions.csv``: the original query, offered intent options, simulated-user
reply, focal scope, conflict, and belief snapshots before and after each reply.
This command exports that telemetry without changing the source artifacts or
calling an LLM.

The literal rendered question sentence is deliberately *not* fabricated here.
It was not persisted in the prediction artifacts, so this exporter records the
saved scope and options that define its semantic content and labels the
question text as unavailable.  Recreating wording would require the exact
source snapshot and template, and would be a regeneration rather than a
recovery.

Outputs:
* ``dialogue_events.csv``: one row per saved clarification turn;
* ``condition_summary.csv``: per-condition simulated-user diagnostics;
* ``RECOVERY_NOTES.md``: provenance and interpretation boundaries.

The response diagnostics are intentionally option-anchored.  A reply counts
as uniquely matched only when it explicitly identifies one offered option
under the project's conservative normalizer; an unmatched free-form reply is
reported, not silently interpreted as an error or a success.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.explanation_metrics import _unique_option_match

# Large CLINC150 belief traces can exceed Python's conservative CSV default.
csv.field_size_limit(10_000_000)

DEFAULT_METHODS = ("bgc_k1", "bgc_k5")
DEFAULT_CONDITION_TOKEN = "hierarchy--hcd--leaf_only--openai_customer_agent--full"

EVENT_COLUMNS = (
    "source_prediction_path",
    "dataset",
    "classifier",
    "seed",
    "method",
    "condition",
    "row_id",
    "turn_index",
    "query",
    "true_intent",
    "final_prediction",
    "final_status",
    "final_correct",
    "final_turns",
    "scope",
    "options",
    "simulated_response",
    "response_option_match",
    "response_option_match_state",
    "true_intent_offered",
    "matched_option_is_true_intent",
    "conflict",
    "belief_before_matched_option",
    "belief_after_matched_option",
    "belief_before_true_intent",
    "belief_after_true_intent",
    "question_text_status",
)

SUMMARY_COLUMNS = (
    "source_prediction_path",
    "dataset",
    "classifier",
    "seed",
    "method",
    "condition",
    "rows",
    "dialogue_rows",
    "dialogue_row_rate",
    "turn_events",
    "nonempty_response_events",
    "unique_option_match_events",
    "unique_option_match_rate",
    "true_intent_offered_events",
    "matched_true_intent_events",
    "matched_true_intent_rate_when_offered",
    "belief_raised_for_matched_option_events",
    "belief_raised_for_matched_option_rate",
    "belief_raised_for_true_intent_events",
    "belief_raised_for_true_intent_rate",
    "asked_final_accuracy",
    "all_final_accuracy",
    "malformed_rows",
)


def _json_list(value: Any, *, field: str, row_id: str) -> list[Any]:
    """Decode one list-valued telemetry field and reject malformed rows."""
    try:
        decoded = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as error:
        raise ValueError(f"row_id={row_id} has malformed {field}") from error
    if not isinstance(decoded, list):
        raise TypeError(f"row_id={row_id} {field} must be a list")
    return decoded


def _beliefs(value: Any, *, row_id: str) -> list[dict[str, float]]:
    """Decode saved belief snapshots, retaining only numeric belief values."""
    entries = _json_list(value, field="belief_trace", row_id=row_id)
    if not entries:
        raise ValueError(f"row_id={row_id} has an empty belief_trace")
    beliefs: list[dict[str, float]] = []
    for entry in entries:
        if not isinstance(entry, Mapping) or not isinstance(
            entry.get("belief"), Mapping
        ):
            raise TypeError(f"row_id={row_id} has a malformed belief_trace entry")
        beliefs.append(
            {str(key): float(amount) for key, amount in entry["belief"].items()}
        )
    return beliefs


def _as_bool(value: Any) -> bool:
    """Parse persisted boolean-like CSV values without truthiness surprises."""
    return str(value).strip().lower() in {"1", "true", "yes"}


def _finite_float(value: Any) -> float | None:
    """Return a finite telemetry number, or ``None`` for missing values."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _condition_metadata(input_root: Path, predictions_path: Path) -> dict[str, str]:
    """Recover standard experiment coordinates from a prediction-file path."""
    relative = predictions_path.relative_to(input_root)
    parts = relative.parts
    method_index = next(
        (index for index, part in enumerate(parts) if part in DEFAULT_METHODS), None
    )
    if method_index is None or method_index < 3 or method_index + 3 != len(parts):
        raise ValueError(f"unexpected BGC prediction path: {predictions_path}")
    return {
        "source_prediction_path": str(predictions_path),
        "dataset": parts[method_index - 3],
        "classifier": parts[method_index - 2],
        "seed": parts[method_index - 1],
        "method": parts[method_index],
        "condition": parts[method_index + 1],
    }


def _find_predictions(
    input_root: Path,
    *,
    methods: Sequence[str],
    condition_contains: str | None,
    datasets: set[str] | None,
    classifiers: set[str] | None,
    seeds: set[str] | None,
) -> list[Path]:
    """Find source files without assuming a particular experiment ID."""
    result: list[Path] = []
    for path in sorted(input_root.rglob("predictions.csv")):
        try:
            metadata = _condition_metadata(input_root, path)
        except ValueError:
            continue
        if metadata["method"] not in methods:
            continue
        if condition_contains and condition_contains not in metadata["condition"]:
            continue
        if datasets and metadata["dataset"] not in datasets:
            continue
        if classifiers and metadata["classifier"] not in classifiers:
            continue
        if seeds and metadata["seed"] not in seeds:
            continue
        result.append(path)
    return result


def _normalize_seed_selectors(
    seeds: Iterable[str] | None,
) -> set[str] | None:
    """Normalize CLI-friendly seed selectors to artifact directory names."""
    if seeds is None:
        return None

    normalized: set[str] = set()
    for value in seeds:
        raw = str(value).strip()
        match = re.fullmatch(r"(?:seed-)?(\d+)", raw)
        if not match:
            raise ValueError(f"Invalid seed selector {value!r}; use 42 or seed-00042.")
        normalized.add(f"seed-{int(match.group(1)):05d}")
    return normalized


def _event_row(
    metadata: Mapping[str, str],
    row: Mapping[str, str],
    *,
    turn_index: int,
    options: Sequence[Any],
    response: Any,
    scope: Any,
    conflict: Any,
    before: Mapping[str, float],
    after: Mapping[str, float],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Produce a safe semantic event and counters for one clarification turn."""
    true_intent = str(row.get("true_intent", ""))
    response_text = str(response)
    option_labels = [str(option) for option in options]
    matched_option = _unique_option_match(response_text, option_labels)
    true_offered = true_intent in option_labels
    is_match = matched_option is not None
    is_true_match = bool(is_match and matched_option == true_intent)
    matched_raised = bool(
        is_match
        and after.get(str(matched_option), 0.0) > before.get(str(matched_option), 0.0)
    )
    truth_raised = after.get(true_intent, 0.0) > before.get(true_intent, 0.0)

    counters = {
        "turn_events": 1,
        "nonempty_response_events": int(bool(response_text.strip())),
        "unique_option_match_events": int(is_match),
        "true_intent_offered_events": int(true_offered),
        "matched_true_intent_events": int(is_true_match),
        "belief_raised_for_matched_option_events": int(matched_raised),
        "belief_raised_for_true_intent_events": int(truth_raised),
    }
    event = {
        **metadata,
        "row_id": str(row.get("row_id", "")),
        "turn_index": turn_index + 1,
        "query": str(row.get("query", "")),
        "true_intent": true_intent,
        "final_prediction": str(row.get("predicted_intent") or ""),
        "final_status": str(row.get("status", "")),
        "final_correct": _as_bool(row.get("correct")),
        "final_turns": int(float(row.get("turns", 0) or 0)),
        "scope": str(scope),
        "options": json.dumps(option_labels, ensure_ascii=False),
        "simulated_response": response_text,
        "response_option_match": matched_option or "",
        "response_option_match_state": "unique_option_match"
        if is_match
        else "unmatched_or_ambiguous",
        "true_intent_offered": true_offered,
        "matched_option_is_true_intent": is_true_match if true_offered else "",
        "conflict": _finite_float(conflict),
        "belief_before_matched_option": (
            before.get(str(matched_option), 0.0) if is_match else ""
        ),
        "belief_after_matched_option": (
            after.get(str(matched_option), 0.0) if is_match else ""
        ),
        "belief_before_true_intent": before.get(true_intent, 0.0),
        "belief_after_true_intent": after.get(true_intent, 0.0),
        # The rendered string was never written into predictions.csv.  Do not
        # disguise a reconstructed template as an original conversation log.
        "question_text_status": "not_persisted_scope_and_options_recovered",
    }
    return event, counters


def _proportion(numerator: int, denominator: int) -> float | None:
    """Avoid pretending an unavailable denominator is a zero-rate result."""
    return numerator / denominator if denominator else None


def _recover_file(
    input_root: Path,
    predictions_path: Path,
    event_writer: csv.DictWriter,
) -> dict[str, Any]:
    """Stream one condition, write its events, and return its diagnostic row."""
    metadata = _condition_metadata(input_root, predictions_path)
    counts: Counter[str] = Counter()
    with predictions_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            counts["rows"] += 1
            row_id = str(row.get("row_id", ""))
            try:
                options_by_turn = _json_list(
                    row.get("option_sets"), field="option_sets", row_id=row_id
                )
                responses = _json_list(
                    row.get("responses"), field="responses", row_id=row_id
                )
                scopes = _json_list(row.get("scopes"), field="scopes", row_id=row_id)
                conflicts = _json_list(
                    row.get("conflicts"), field="conflicts", row_id=row_id
                )
                beliefs = _beliefs(row.get("belief_trace"), row_id=row_id)
                turns = len(responses)
                if not (
                    len(options_by_turn) == turns
                    and len(scopes) == turns
                    and len(conflicts) == turns
                    and len(beliefs) == turns + 1
                ):
                    raise ValueError(
                        f"row_id={row_id} inconsistent turn telemetry: "
                        f"options={len(options_by_turn)}, responses={turns}, "
                        f"scopes={len(scopes)}, conflicts={len(conflicts)}, "
                        f"beliefs={len(beliefs)}"
                    )
            except (TypeError, ValueError):
                counts["malformed_rows"] += 1
                continue

            correct = _as_bool(row.get("correct"))
            counts["all_correct_rows"] += int(correct)
            if turns:
                counts["dialogue_rows"] += 1
                counts["asked_correct_rows"] += int(correct)
            for turn_index, response in enumerate(responses):
                event, event_counts = _event_row(
                    metadata,
                    row,
                    turn_index=turn_index,
                    options=options_by_turn[turn_index],
                    response=response,
                    scope=scopes[turn_index],
                    conflict=conflicts[turn_index],
                    before=beliefs[turn_index],
                    after=beliefs[turn_index + 1],
                )
                event_writer.writerow(event)
                counts.update(event_counts)

    rows = counts["rows"]
    dialogue_rows = counts["dialogue_rows"]
    events = counts["turn_events"]
    true_offered = counts["true_intent_offered_events"]
    matches = counts["unique_option_match_events"]
    return {
        **metadata,
        "rows": rows,
        "dialogue_rows": dialogue_rows,
        "dialogue_row_rate": _proportion(dialogue_rows, rows),
        "turn_events": events,
        "nonempty_response_events": counts["nonempty_response_events"],
        "unique_option_match_events": matches,
        "unique_option_match_rate": _proportion(matches, events),
        "true_intent_offered_events": true_offered,
        "matched_true_intent_events": counts["matched_true_intent_events"],
        "matched_true_intent_rate_when_offered": _proportion(
            counts["matched_true_intent_events"], true_offered
        ),
        "belief_raised_for_matched_option_events": counts[
            "belief_raised_for_matched_option_events"
        ],
        "belief_raised_for_matched_option_rate": _proportion(
            counts["belief_raised_for_matched_option_events"], matches
        ),
        "belief_raised_for_true_intent_events": counts[
            "belief_raised_for_true_intent_events"
        ],
        "belief_raised_for_true_intent_rate": _proportion(
            counts["belief_raised_for_true_intent_events"], events
        ),
        "asked_final_accuracy": _proportion(
            counts["asked_correct_rows"], dialogue_rows
        ),
        "all_final_accuracy": _proportion(counts["all_correct_rows"], rows),
        "malformed_rows": counts["malformed_rows"],
    }


def _write_notes(output_dir: Path, *, input_root: Path, conditions: int) -> None:
    """Write the recovery boundary beside the exported data."""
    text = f"""# Dialogue recovery notes

Source root: `{input_root}`
Recovered conditions: {conditions}

This export is a read-only view of saved BGC prediction telemetry. Each event
contains the original benchmark query, the offered options, the simulated-user
reply, scope, conflict, and the saved belief before and after the reply.

## What is exact

- query, option set, reply, focal scope, conflict, final action, and belief
  snapshots are recovered directly from `predictions.csv`;
- condition coordinates identify the source artifact exactly.

## What is not available

The literal question string sent to the simulated user was not saved in the
prediction artifacts. `scope` and `options` preserve the semantic question;
`question_text_status` identifies this boundary. Do not present regenerated
wording as a recovered original transcript.

## How to read simulated-user diagnostics

`unique_option_match_rate` is a conservative lexical match to an offered
option. It is not a judgement of whether the user's free-form reply was
reasonable. `matched_true_intent_rate_when_offered` is a benchmark-gold proxy
only: the simulated user is intentionally not given the row's gold label.
Human/user alignment requires Study 2 rather than this benchmark proxy.
"""
    (output_dir / "RECOVERY_NOTES.md").write_text(text, encoding="utf-8")


def recover_dialogues(
    input_root: Path,
    output_dir: Path,
    *,
    methods: Sequence[str] = DEFAULT_METHODS,
    condition_contains: str | None = DEFAULT_CONDITION_TOKEN,
    datasets: Iterable[str] | None = None,
    classifiers: Iterable[str] | None = None,
    seeds: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Export selected BGC logs and return one diagnostic record per condition."""
    input_root = input_root.resolve()
    output_dir = output_dir.resolve()
    if not input_root.is_dir():
        raise ValueError(f"input root does not exist: {input_root}")
    accepted_methods = tuple(methods)
    unknown_methods = sorted(set(accepted_methods) - set(DEFAULT_METHODS))
    if unknown_methods:
        raise ValueError(f"unsupported BGC methods: {unknown_methods}")
    conditions = _find_predictions(
        input_root,
        methods=accepted_methods,
        condition_contains=condition_contains,
        datasets=set(datasets) if datasets else None,
        classifiers=set(classifiers) if classifiers else None,
        seeds=_normalize_seed_selectors(seeds),
    )
    if not conditions:
        raise ValueError(f"no matching BGC predictions under {input_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    event_path = output_dir / "dialogue_events.csv"
    with event_path.open("w", encoding="utf-8", newline="") as stream:
        event_writer = csv.DictWriter(stream, fieldnames=EVENT_COLUMNS)
        event_writer.writeheader()
        summaries = [
            _recover_file(input_root, path, event_writer) for path in conditions
        ]
    with (output_dir / "condition_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        summary_writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS)
        summary_writer.writeheader()
        summary_writer.writerows(summaries)
    _write_notes(output_dir, input_root=input_root, conditions=len(conditions))
    return summaries


def main() -> int:
    """Parse CLI options, recover logs, and print a compact completion record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--condition-contains", default=DEFAULT_CONDITION_TOKEN)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--classifiers", nargs="+")
    parser.add_argument("--seeds", nargs="+")
    args = parser.parse_args()
    summaries = recover_dialogues(
        args.input_root,
        args.output_dir,
        methods=tuple(args.methods),
        condition_contains=args.condition_contains or None,
        datasets=args.datasets,
        classifiers=args.classifiers,
        seeds=args.seeds,
    )
    event_count = sum(int(record["turn_events"]) for record in summaries)
    print(
        json.dumps(
            {
                "conditions": len(summaries),
                "turn_events": event_count,
                "output_dir": str(args.output_dir.resolve()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
