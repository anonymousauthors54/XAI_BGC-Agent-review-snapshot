"""Test baseline metric, label-mapping, and coverage primitives."""

import numpy as np
import pytest

from src.experiments.baseline_run import map_label_response, parse_ranked_labels
from src.experiments.baselines import (
    candidate_set_metrics,
    coverage_matched_threshold,
    lac_calibration_quantile,
    lac_prediction_sets,
    select_alpha_by_accuracy,
    selective_predictions,
    top_k_prediction_sets,
)
from src.experiments.metrics import classification_metrics


def test_lac_uses_true_class_scores_and_builds_ranked_sets():
    probabilities = np.asarray([[0.8, 0.2], [0.4, 0.6], [0.7, 0.3]])
    quantile = lac_calibration_quantile(
        probabilities,
        ["a", "b"],
        ["a", "b", "a"],
        alpha=0.34,
    )
    sets = lac_prediction_sets(
        np.asarray([[0.55, 0.45], [0.2, 0.8]]),
        ["a", "b"],
        calibration_quantile=quantile,
    )

    assert quantile == pytest.approx(0.4)
    assert sets == ((), ("b",))


def test_top_k_sets_are_probability_ranked_and_stable():
    sets = top_k_prediction_sets(
        np.asarray([[0.2, 0.7, 0.1], [0.5, 0.5, 0.0]]),
        ["a", "b", "c"],
        k=2,
    )

    assert sets == (("b", "a"), ("a", "b"))


def test_selective_threshold_is_calibration_only_and_coverage_matched():
    threshold = coverage_matched_threshold(
        [0.1, 0.2, 0.3, 0.4],
        target_coverage=0.5,
    )
    predictions = selective_predictions(
        np.asarray([[0.6, 0.4], [0.2, 0.8]]),
        ["a", "b"],
        threshold=threshold,
    )

    assert threshold == pytest.approx(0.2)
    assert predictions == ("a", "b")


def test_zero_target_coverage_abstains_on_every_example():
    threshold = coverage_matched_threshold(
        [0.5, 0.8, 1.0],
        target_coverage=0.0,
    )
    assert threshold > 1.0


def test_unmappable_direct_label_stays_unresolved_for_b5():
    assert map_label_response("not an intent", ("cash", "transfer")) is None


def test_b5_top3_parser_requires_exact_registered_distinct_labels():
    labels = ("cash", "transfer", "card", "loan")
    assert parse_ranked_labels(
        '{"labels":["cash","transfer","card"]}', labels, k=3
    ) == ("cash", "transfer", "card")
    assert parse_ranked_labels('{"labels":["cash","cash","card"]}', labels, k=3) == ()
    assert parse_ranked_labels('{"labels":["cash","transfer"]}', labels, k=3) == ()
    assert (
        parse_ranked_labels('{"labels":["cash","unknown","card"]}', labels, k=3) == ()
    )


def test_alpha_selection_maximises_accuracy_with_conservative_tie_break():
    assert select_alpha_by_accuracy({0.1: 0.8, 0.03: 0.8, 0.01: 0.7}) == 0.03


def test_candidate_metrics_keep_set_coverage_distinct_from_accuracy():
    metrics = candidate_set_metrics(
        ["a", "b", "c"],
        [("a", "b"), (), ("a", "c")],
    )

    assert metrics == {
        "set_coverage": pytest.approx(2 / 3),
        "average_set_size": pytest.approx(4 / 3),
        "singleton_rate": 0.0,
        "empty_set_rate": pytest.approx(1 / 3),
        "empty_set_n": 1,
    }


def test_unseen_label_policy_changes_only_the_configured_denominator():
    metrics = classification_metrics(
        ["seen", "unknown"],
        ["seen", None],
        training_labels=["seen"],
        unseen_test_label_policy="exclude_clinc_oos",
    )

    assert metrics["n"] == 1
    assert metrics["final_accuracy"] == 1.0
    assert metrics["coverage"] == 1.0
    assert metrics["unseen_test_n"] == 1
    assert metrics["excluded_unseen_test_n"] == 1


def test_seen_class_accuracy_can_be_omitted_by_policy():
    metrics = classification_metrics(
        ["seen"],
        ["seen"],
        training_labels=["seen"],
        report_seen_class_accuracy=False,
    )

    assert "seen_class_accuracy" not in metrics
