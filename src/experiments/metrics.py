"""Locked metric definitions for per-example benchmark outputs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score


def classification_metrics(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str | None],
    *,
    training_labels: Sequence[str],
    unseen_test_label_policy: str = "report_and_score_incorrect",
    report_seen_class_accuracy: bool = True,
) -> dict[str, float | int | None]:
    """Compute configured final-decision metrics.

    ``exclude_clinc_oos`` removes labels absent from the training inventory
    from accuracy/F1/coverage denominators while retaining their counts in the
    telemetry. This makes the policy explicit instead of silently scoring an
    out-of-scope label as an ordinary in-scope error.
    """
    valid_policies = {"report_and_score_incorrect", "exclude_clinc_oos"}
    if unseen_test_label_policy not in valid_policies:
        raise ValueError(
            f"unseen_test_label_policy must be one of {sorted(valid_policies)}"
        )
    truth = np.asarray(tuple(str(label) for label in true_labels), dtype=object)
    predictions = np.asarray(tuple(predicted_labels), dtype=object)
    if len(truth) == 0 or len(truth) != len(predictions):
        raise ValueError("true and predicted labels must have equal non-zero length")

    returned = np.asarray([label is not None for label in predictions], dtype=bool)
    correct = predictions == truth
    training_set = {str(label) for label in training_labels}
    seen = np.asarray([label in training_set for label in truth], dtype=bool)
    scored = (
        seen
        if unseen_test_label_policy == "exclude_clinc_oos"
        else np.ones(len(truth), dtype=bool)
    )
    if not scored.any():
        raise ValueError("no evaluation rows remain after unseen-label filtering")
    scored_truth = truth[scored]
    scored_predictions = predictions[scored]
    scored_returned = returned[scored]
    filled = np.asarray(
        [
            label if label is not None else "__unresolved__"
            for label in scored_predictions
        ]
    )
    metrics: dict[str, float | int | None] = {
        "n": int(scored.sum()),
        "final_accuracy": float(correct[scored].mean()),
        "macro_f1": float(
            f1_score(scored_truth, filled, average="macro", zero_division=0)
        ),
        "coverage": float(scored_returned.mean()),
        "accuracy_returned": (
            float(correct[scored][scored_returned].mean())
            if scored_returned.any()
            else None
        ),
        "abstention_rate": float((~scored_returned).mean()),
        "seen_class_n": int(seen.sum()),
        "unseen_test_n": int((~seen).sum()),
        "unseen_test_rate": float((~seen).mean()),
        "excluded_unseen_test_n": int((~scored).sum()),
    }
    if report_seen_class_accuracy:
        metrics["seen_class_accuracy"] = (
            float(correct[seen].mean()) if seen.any() else None
        )
    return metrics
