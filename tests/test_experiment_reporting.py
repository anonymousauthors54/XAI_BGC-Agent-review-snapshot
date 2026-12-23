"""Test benchmark summaries and per-example reporting calculations."""

import pandas as pd
import pytest

from src.experiments.explanation_metrics import (
    branch_outcome_metrics,
    response_anchored_metrics,
)
from src.experiments.reporting import (
    RunRecord,
    benchmark_summary,
    interaction_decomposition,
    mean_t_interval,
    outcome_frame,
    paired_ablation_frame,
    paired_returned_prediction_frame,
    write_report_tables,
)
from src.utils.faithfulness import FaithfulnessValidator


def make_record(tmp_path, name, correct, *, method, condition):
    path = tmp_path / name
    path.mkdir()
    pd.DataFrame({"row_id": range(len(correct)), "correct": correct}).to_csv(
        path / "predictions.csv", index=False
    )
    return RunRecord(
        path=path,
        dataset="sample",
        classifier="logistic",
        seed=42,
        method=method,
        condition=condition,
        mode="smoke",
        git_dirty=True,
        spec_sha256="digest",
        source_sha256=None,
        metrics={"final_accuracy": sum(correct) / len(correct)},
    )


def test_single_run_interval_is_explicitly_degenerate():
    assert mean_t_interval([0.8]) == (0.8, 0.0, 0.8, 0.8)


def test_faithfulness_alignment_ignores_internal_hierarchy_nodes():
    result = FaithfulnessValidator(
        valid_intents=("cash", "card")
    ).test_prediction_belief_alignment(
        "card",
        {"payments": 1.0, "cash": 0.4, "card": 0.6, "Uncertainty": 0.2},
    )

    assert result["passed"] is True
    assert result["highest_belief_intent"] == "card"


def test_commitment_consistency_does_not_require_global_argmax():
    result = FaithfulnessValidator(
        valid_intents=("cash", "card")
    ).test_commitment_belief_consistency(
        "cash",
        0.4,
        {"payments": 1.0, "cash": 0.4, "card": 0.6, "Uncertainty": 0.2},
    )

    assert result["passed"] is True


def test_summary_aggregates_runs_instead_of_pooling_examples(tmp_path):
    records = [
        make_record(tmp_path, "a", [True, False], method="b1", condition="smoke"),
        RunRecord(
            path=tmp_path / "b",
            dataset="sample",
            classifier="logistic",
            seed=43,
            method="b1",
            condition="smoke",
            mode="smoke",
            git_dirty=True,
            spec_sha256="digest",
            source_sha256=None,
            metrics={"final_accuracy": 1.0},
        ),
    ]

    summary = benchmark_summary(records)

    assert summary.loc[0, "n_runs"] == 2
    assert summary.loc[0, "final_accuracy_mean"] == pytest.approx(0.75)


def test_paired_ablation_requires_and_uses_aligned_rows(tmp_path):
    reference = make_record(
        tmp_path,
        "reference",
        [True, False, True, False],
        method="bgc_k5",
        condition="hierarchy--hcd--leaf_only--smoke",
    )
    candidate = make_record(
        tmp_path,
        "candidate",
        [True, True, False, False],
        method="b1",
        condition="smoke",
    )

    frame = paired_ablation_frame(
        [candidate, reference],
        reference_method="bgc_k5",
        reference_condition_contains="hierarchy--hcd--leaf_only",
        bootstrap_samples=100,
        confidence_level=0.95,
        seed=42,
    )

    assert frame.loc[0, "n_pairs"] == 4
    assert frame.loc[0, "accuracy_delta"] == 0.0
    assert frame.loc[0, "candidate_only_correct"] == 1
    assert frame.loc[0, "reference_only_correct"] == 1


def test_outcome_frame_separates_full_split_and_returned_accuracy(tmp_path):
    record = make_record(
        tmp_path,
        "selective",
        [True, False, False, False],
        method="b2",
        condition="coverage-0.75--smoke",
    )
    pd.DataFrame(
        {
            "row_id": range(4),
            "true_intent": ["a", "x", "y", "z"],
            "predicted_intent": ["a", "b", None, None],
            "correct": [True, False, False, False],
        }
    ).to_csv(record.path / "predictions.csv", index=False)

    frame = outcome_frame([record])

    assert frame.loc[0, "n"] == 4
    assert frame.loc[0, "returned_n"] == 2
    assert frame.loc[0, "final_accuracy"] == pytest.approx(0.25)
    assert frame.loc[0, "accuracy_returned"] == pytest.approx(0.5)
    assert frame.loc[0, "coverage"] == pytest.approx(0.5)
    assert frame.loc[0, "abstention_rate"] == pytest.approx(0.5)
    assert frame.loc[0, "set_coverage"] == pytest.approx(0.25)
    assert frame.loc[0, "average_set_size"] == pytest.approx(1.0)
    assert frame.loc[0, "singleton_rate"] == pytest.approx(0.5)


def test_outcome_frame_uses_original_set_for_cicc_metrics(tmp_path):
    record = make_record(
        tmp_path,
        "conformal",
        [True, False, False],
        method="b4",
        condition="alpha-0.0100--smoke",
    )
    pd.DataFrame(
        {
            "row_id": range(3),
            "true_intent": ["a", "b", "c"],
            "predicted_intent": ["a", "x", "z"],
            "correct": [True, False, False],
            "candidate_set": ['["a", "x"]', '["x", "b", "y"]', "[]"],
        }
    ).to_csv(record.path / "predictions.csv", index=False)

    frame = outcome_frame([record])

    assert frame.loc[0, "set_coverage"] == pytest.approx(2 / 3)
    assert frame.loc[0, "average_set_size"] == pytest.approx(2.5)
    assert frame.loc[0, "singleton_rate"] == pytest.approx(0.0)


def test_matched_returned_analysis_uses_only_shared_committed_rows(tmp_path):
    reference = make_record(
        tmp_path,
        "reference-returned",
        [True, False, False, False],
        method="bgc_k5",
        condition="hierarchy--hcd--leaf_only--smoke",
    )
    candidate = make_record(
        tmp_path,
        "candidate-returned",
        [True, True, False, False],
        method="b2",
        condition="coverage-0.75--smoke",
    )
    pd.DataFrame(
        {
            "row_id": range(4),
            "predicted_intent": ["a", "b", None, "d"],
            "correct": [True, False, False, False],
        }
    ).to_csv(reference.path / "predictions.csv", index=False)
    pd.DataFrame(
        {
            "row_id": range(4),
            "predicted_intent": ["a", "b", "c", None],
            "correct": [True, True, False, False],
        }
    ).to_csv(candidate.path / "predictions.csv", index=False)

    frame = paired_returned_prediction_frame(
        [candidate, reference],
        reference_method="bgc_k5",
        reference_condition_contains="hierarchy--hcd--leaf_only",
        bootstrap_samples=100,
        confidence_level=0.95,
        seed=42,
    )

    assert frame.loc[0, "n_full_pairs"] == 4
    assert frame.loc[0, "n_both_returned"] == 2
    assert frame.loc[0, "candidate_only_returned_n"] == 1
    assert frame.loc[0, "reference_only_returned_n"] == 1
    assert frame.loc[0, "candidate_accuracy_on_common_returned"] == pytest.approx(1.0)
    assert frame.loc[0, "reference_accuracy_on_common_returned"] == pytest.approx(0.5)
    assert frame.loc[0, "accuracy_delta_common_returned"] == pytest.approx(0.5)
    assert frame.loc[0, "mcnemar_p"] == pytest.approx(1.0)
    assert frame.loc[0, "mcnemar_p_holm"] == pytest.approx(1.0)


def test_interaction_decomposition_separates_cq_rows(tmp_path):
    record = make_record(
        tmp_path,
        "interactive",
        [True, False, True, True],
        method="bgc_k5",
        condition="hierarchy--hcd--leaf_only--smoke",
    )
    pd.DataFrame(
        {
            "row_id": range(4),
            "correct": [True, False, True, True],
            "turns": [0, 1, 2, 0],
        }
    ).to_csv(record.path / "predictions.csv", index=False)

    frame = interaction_decomposition([record])

    assert frame.loc[0, "no_cq_n"] == 2
    assert frame.loc[0, "cq_n"] == 2
    assert frame.loc[0, "no_cq_accuracy"] == 1.0
    assert frame.loc[0, "cq_accuracy"] == 0.5


def test_write_report_tables_adds_faithfulness_from_saved_hybrid_trace(tmp_path):
    record = make_record(
        tmp_path,
        "faithful",
        [True],
        method="bgc_k5",
        condition="hierarchy--hcd--leaf_only--smoke",
    )
    pd.DataFrame(
        {
            "row_id": [0],
            "query": ["cash query"],
            "true_intent": ["card"],
            "predicted_intent": ["cash"],
            "confidence": [0.8],
            "correct": [True],
            "turns": [1],
            "belief_trace": [
                (
                    '[{"turn": 0, "belief": {"cash": 0.4, "card": 0.6, '
                    '"Uncertainty": 0.5}}, '
                    '{"turn": 1, "belief": {"cash": 0.8, "card": 0.2, '
                    '"Uncertainty": 0.1}}]'
                )
            ],
        }
    ).to_csv(record.path / "predictions.csv", index=False)

    paths = write_report_tables(
        [record],
        tmp_path / "report",
        reference_method="bgc_k5",
        reference_condition_contains="hierarchy--hcd--leaf_only",
        bootstrap_samples=10,
        confidence_level=0.95,
        seed=42,
    )

    inventory = pd.read_csv(paths["inventory"])
    summary = pd.read_csv(paths["summary"])
    assert inventory.loc[0, "faithfulness_rate"] == pytest.approx(1.0)
    assert inventory.loc[0, "faithfulness_validated_n"] == 1
    assert inventory.loc[0, "gold_belief_monotonicity_pass_rate"] == pytest.approx(0.0)
    assert summary.loc[0, "faithfulness_rate_mean"] == pytest.approx(1.0)


def test_faithfulness_is_not_applicable_to_non_hybrid_rows(tmp_path):
    record = make_record(
        tmp_path,
        "baseline",
        [True],
        method="b1",
        condition="smoke",
    )
    paths = write_report_tables(
        [record],
        tmp_path / "report",
        reference_method="bgc_k5",
        reference_condition_contains="hierarchy--hcd--leaf_only",
        bootstrap_samples=10,
        confidence_level=0.95,
        seed=42,
    )
    inventory = pd.read_csv(paths["inventory"])
    assert pd.isna(inventory.loc[0, "faithfulness_rate"])


def test_write_report_tables_adds_selective_curves_and_aucs(tmp_path):
    record = make_record(
        tmp_path,
        "selective",
        [True, True, False, False],
        method="b1",
        condition="smoke",
    )
    pd.DataFrame(
        {
            "row_id": range(4),
            "predicted_intent": ["a", "b", "c", "d"],
            "true_intent": ["a", "b", "x", "y"],
            "confidence": [0.9, 0.8, 0.2, 0.1],
            "turns": [0, 0, 0, 0],
        }
    ).to_csv(record.path / "predictions.csv", index=False)

    paths = write_report_tables(
        [record],
        tmp_path / "report",
        reference_method="bgc_k5",
        reference_condition_contains="hierarchy--hcd--leaf_only",
        bootstrap_samples=10,
        confidence_level=0.95,
        seed=42,
    )

    inventory = pd.read_csv(paths["inventory"])
    assert inventory.loc[0, "risk_coverage_auc"] == pytest.approx(0.2708333333)
    assert inventory.loc[0, "accuracy_coverage_auc"] == pytest.approx(0.7291666667)
    assert inventory.loc[0, "burden_coverage_auc"] == pytest.approx(0.0)
    curves = pd.read_csv(paths["selective_curves"])
    assert len(curves) == 21
    assert {"threshold", "coverage", "accuracy", "avg_burden"}.issubset(curves.columns)


def test_selective_metrics_are_not_applicable_without_confidence(tmp_path):
    record = make_record(
        tmp_path,
        "no-confidence",
        [True],
        method="b5",
        condition="smoke",
    )
    paths = write_report_tables(
        [record],
        tmp_path / "report",
        reference_method="bgc_k5",
        reference_condition_contains="hierarchy--hcd--leaf_only",
        bootstrap_samples=10,
        confidence_level=0.95,
        seed=42,
    )
    inventory = pd.read_csv(paths["inventory"])
    assert pd.isna(inventory.loc[0, "risk_coverage_auc"])
    assert pd.read_csv(paths["selective_curves"]).empty


def test_open_rephrase_is_not_counted_as_option_response_failure() -> None:
    frame = pd.DataFrame(
        {
            "belief_trace": [
                (
                    '[{"turn": 0, "belief": {"cash": 0.4, "card": 0.6}}, '
                    '{"turn": 1, "belief": {"cash": 0.8, "card": 0.2}}]'
                ),
                (
                    '[{"turn": 0, "belief": {"cash": 0.3, "card": 0.7}}, '
                    '{"turn": 1, "belief": {"cash": 0.2, "card": 0.8}}]'
                ),
            ],
            "option_sets": ['[["cash", "card"]]', "[[]]"],
            "responses": ['["cash"]', '["please explain more"]'],
            "conflicts": ["[0.2]", "[0.3]"],
        }
    )

    metrics = response_anchored_metrics(frame, label_count=2)

    assert metrics["choice_turn_rate"] == pytest.approx(0.5)
    assert metrics["open_rephrase_turn_rate"] == pytest.approx(0.5)
    assert metrics["scope_responsiveness"] == pytest.approx(1.0)
    assert metrics["belief_response_alignment"] == pytest.approx(1.0)


def test_branch_outcome_metrics_scores_each_branch_separately() -> None:
    # Row 1 is an option turn whose reply raises belief on the true intent; row 2
    # is a rephrase turn whose reply lowers it. Each branch must be scored in its
    # own denominator, and each count reported so a tiny branch is visible.
    frame = pd.DataFrame(
        {
            "true_intent": ["cash", "cash"],
            "belief_trace": [
                (
                    '[{"turn": 0, "belief": {"cash": 0.4, "card": 0.6}}, '
                    '{"turn": 1, "belief": {"cash": 0.8, "card": 0.2}}]'
                ),
                (
                    '[{"turn": 0, "belief": {"cash": 0.3, "card": 0.7}}, '
                    '{"turn": 1, "belief": {"cash": 0.2, "card": 0.8}}]'
                ),
            ],
            "option_sets": ['[["cash", "card"]]', "[[]]"],
            "responses": ['["cash"]', '["please explain more"]'],
        }
    )

    metrics = branch_outcome_metrics(frame)

    assert metrics["choice_turn_n"] == 1
    assert metrics["choice_gold_belief_gain_rate"] == pytest.approx(1.0)
    assert metrics["rephrase_turn_n"] == 1
    assert metrics["rephrase_gold_belief_gain_rate"] == pytest.approx(0.0)


def test_branch_outcome_metrics_reports_not_applicable_without_clarification() -> None:
    frame = pd.DataFrame(
        {
            "true_intent": ["cash"],
            "belief_trace": ['[{"turn": 0, "belief": {"cash": 0.9}}]'],
            "option_sets": ["[]"],
            "responses": ["[]"],
        }
    )

    metrics = branch_outcome_metrics(frame)

    assert metrics["rephrase_gold_belief_gain_rate"] is None
    assert metrics["choice_gold_belief_gain_rate"] is None


def test_write_report_tables_adds_response_anchored_metrics(tmp_path):
    record = make_record(
        tmp_path,
        "response-anchored",
        [True, True],
        method="bgc_k5",
        condition="hierarchy--hcd--leaf_only--smoke",
    )
    trace = (
        '[{"turn": 0, "belief": {"cash": 0.4, "card": 0.6, '
        '"Uncertainty": 0.5}}, '
        '{"turn": 1, "belief": {"cash": 0.8, "card": 0.2, '
        '"Uncertainty": 0.1}}]'
    )
    trace_reversed = (
        '[{"turn": 0, "belief": {"cash": 0.6, "card": 0.4, '
        '"Uncertainty": 0.5}}, '
        '{"turn": 1, "belief": {"cash": 0.2, "card": 0.8, '
        '"Uncertainty": 0.1}}]'
    )
    pd.DataFrame(
        {
            "row_id": [0, 1],
            "true_intent": ["cash", "card"],
            "predicted_intent": ["cash", "card"],
            "confidence": [0.8, 0.8],
            "turns": [1, 1],
            "belief_trace": [trace, trace_reversed],
            "option_sets": ['[["cash", "card"]]', '[["cash", "card"]]'],
            "responses": ['["cash"]', '["card"]'],
            "conflicts": ["[0.25]", "[0.50]"],
        }
    ).to_csv(record.path / "predictions.csv", index=False)

    paths = write_report_tables(
        [record],
        tmp_path / "report",
        reference_method="bgc_k5",
        reference_condition_contains="hierarchy--hcd--leaf_only",
        bootstrap_samples=10,
        confidence_level=0.95,
        seed=42,
    )

    inventory = pd.read_csv(paths["inventory"])
    assert inventory.loc[0, "belief_response_alignment"] == pytest.approx(1.0)
    assert inventory.loc[0, "evidence_informativeness"] == pytest.approx(1.25)
    assert inventory.loc[0, "scope_responsiveness"] == pytest.approx(1.0)
