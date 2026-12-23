"""Response-anchored explanation metrics derived from saved run telemetry."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

RESPONSE_EXPLANATION_METRICS = (
    "belief_response_alignment",
    "evidence_informativeness",
    "choice_turn_rate",
    "open_rephrase_turn_rate",
    "scope_responsiveness",
)

# Gold-anchored, and deliberately kept out of RESPONSE_EXPLANATION_METRICS: these
# read ``true_intent``, which the response-anchored group never does.  They exist
# because the policy's two clarification branches cannot share one measure.  An
# option-based turn can be scored by which option the reply selected; a free-form
# rephrase has no option to select, so the only thing to ask of it is whether the
# reply moved belief toward the label.  Counts ship alongside every rate so a
# branch with a handful of turns cannot be read as a result.
BRANCH_OUTCOME_METRICS = (
    "rephrase_gold_belief_gain_rate",
    "rephrase_turn_n",
    "choice_gold_belief_gain_rate",
    "choice_turn_n",
)


def response_anchored_metrics(
    frame: pd.DataFrame,
    *,
    label_count: int | None = None,
) -> dict[str, float | None]:
    """Measure how saved updates respond to replies and offered options.

    These metrics intentionally do not compare against ``true_intent``. The
    ``label_count`` is the dataset's complete leaf-intent vocabulary and is
    used only to scale conflict overlap against its chance floor.  The
    explicit argument prevents a partial report frame from changing the
    denominator.  The observed labels remain a backwards-compatible fallback
    for standalone analysis of small synthetic frames.
    """
    not_applicable = {key: None for key in RESPONSE_EXPLANATION_METRICS}
    required = {"belief_trace", "option_sets", "responses", "conflicts"}
    if not required.issubset(frame.columns) or frame.empty:
        return not_applicable

    if label_count is None:
        label_count = (
            int(frame["true_intent"].nunique()) if "true_intent" in frame else 0
        )
    if label_count < 2:
        return not_applicable

    alignment_passes = 0
    alignment_total = 0
    choice_turns = 0
    open_rephrase_turns = 0
    responsive_passes = 0
    informativeness: list[float] = []

    for index, row in frame.iterrows():
        traces = _json_list(row["belief_trace"], "belief_trace", index)
        option_sets = _json_list(row["option_sets"], "option_sets", index)
        responses = _json_list(row["responses"], "responses", index)
        conflicts = _json_list(row["conflicts"], "conflicts", index)
        if not traces:
            continue
        turn_count = len(responses)
        if not (
            len(option_sets) == turn_count
            and len(conflicts) == turn_count
            and len(traces) == turn_count + 1
        ):
            raise ValueError(
                f"Inconsistent clarification telemetry in row {index}: "
                f"traces={len(traces)}, options={len(option_sets)}, "
                f"responses={turn_count}, conflicts={len(conflicts)}"
            )

        for turn_index in range(turn_count):
            conflict = float(conflicts[turn_index])
            if not np.isfinite(conflict):
                raise ValueError(f"Non-finite conflict in row {index}")
            # 1 - K is the observed agreement term; label_count / L scales it
            # against the uniform-over-labels chance floor 1 / L.
            informativeness.append((1.0 - conflict) * label_count)

            options = option_sets[turn_index]
            if not options:
                # A no-confident-leaf state deliberately asks for a free-form
                # rephrase. It has no selectable option, so option matching is
                # inapplicable rather than a simulated-user failure.
                open_rephrase_turns += 1
                continue

            choice_turns += 1
            indicated = _unique_option_match(str(responses[turn_index]), options)
            if indicated is None:
                continue
            responsive_passes += 1
            before = _belief(traces[turn_index], index)
            after = _belief(traces[turn_index + 1], index)
            if after.get(indicated, 0.0) > before.get(indicated, 0.0):
                alignment_passes += 1
            alignment_total += 1

    if not informativeness:
        return not_applicable
    return {
        "belief_response_alignment": (
            float(alignment_passes / alignment_total) if alignment_total else None
        ),
        "evidence_informativeness": float(np.mean(informativeness)),
        "choice_turn_rate": float(choice_turns / len(informativeness)),
        "open_rephrase_turn_rate": float(open_rephrase_turns / len(informativeness)),
        "scope_responsiveness": (
            float(responsive_passes / choice_turns) if choice_turns else None
        ),
    }


def branch_outcome_metrics(frame: pd.DataFrame) -> dict[str, float | int | None]:
    """Score each clarification branch by belief movement toward the label.

    Unlike :func:`response_anchored_metrics` this reads ``true_intent``, so it
    measures agreement with the annotator rather than with the user's reply.
    Both branches are reported so the rephrase figure has a comparator; without
    one, a high rate could reflect the corpus rather than the branch.

    A turn passes when belief on the true intent is strictly higher after the
    reply than before it.  Rows the arm never clarified contribute no turns.
    """
    not_applicable: dict[str, float | int | None] = {
        key: None for key in BRANCH_OUTCOME_METRICS
    }
    required = {"belief_trace", "option_sets", "responses", "true_intent"}
    if not required.issubset(frame.columns) or frame.empty:
        return not_applicable

    rephrase_passes = rephrase_total = 0
    choice_passes = choice_total = 0
    for index, row in frame.iterrows():
        traces = _json_list(row["belief_trace"], "belief_trace", index)
        option_sets = _json_list(row["option_sets"], "option_sets", index)
        responses = _json_list(row["responses"], "responses", index)
        if not traces or not option_sets:
            continue
        turn_count = len(responses)
        if len(option_sets) != turn_count or len(traces) != turn_count + 1:
            raise ValueError(
                f"Inconsistent clarification telemetry in row {index}: "
                f"traces={len(traces)}, options={len(option_sets)}, "
                f"responses={turn_count}"
            )
        true_intent = str(row["true_intent"])
        for turn_index in range(turn_count):
            before = _belief(traces[turn_index], index).get(true_intent, 0.0)
            after = _belief(traces[turn_index + 1], index).get(true_intent, 0.0)
            gained = after > before
            if option_sets[turn_index]:
                choice_total += 1
                choice_passes += gained
            else:
                rephrase_total += 1
                rephrase_passes += gained

    if not (rephrase_total or choice_total):
        return not_applicable
    return {
        "rephrase_gold_belief_gain_rate": (
            float(rephrase_passes / rephrase_total) if rephrase_total else None
        ),
        "rephrase_turn_n": int(rephrase_total),
        "choice_gold_belief_gain_rate": (
            float(choice_passes / choice_total) if choice_total else None
        ),
        "choice_turn_n": int(choice_total),
    }


def _json_list(value: Any, field: str, index: Any) -> list[Any]:
    """Decode one serialized list and fail loudly on malformed telemetry."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"Malformed {field} in row {index}") from error
    if not isinstance(value, list):
        raise TypeError(f"{field} in row {index} must be a list")
    return value


def _belief(entry: Any, index: Any) -> dict[str, float]:
    """Return one belief snapshot with numeric values."""
    if not isinstance(entry, dict) or not isinstance(entry.get("belief"), dict):
        raise TypeError(f"Malformed belief trace entry in row {index}")
    return {str(label): float(value) for label, value in entry["belief"].items()}


def _unique_option_match(response: str, options: Sequence[Any]) -> str | None:
    """Map a response to one displayed option without semantic guessing."""
    labels = [str(option) for option in options]
    normalised_response = _normalise(response)
    exact = [label for label in labels if _normalise(label) == normalised_response]
    if len(exact) == 1:
        return exact[0]
    contained = [
        label
        for label in labels
        if _normalise(label) and _normalise(label) in normalised_response
    ]
    return contained[0] if len(contained) == 1 else None


def _normalise(value: str) -> str:
    """Match the reply normalization used by the baseline reply mapper."""
    return " ".join(value.lower().replace("_", " ").split())
