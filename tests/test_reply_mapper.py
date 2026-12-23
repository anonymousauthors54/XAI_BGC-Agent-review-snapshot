"""Test baseline reply parsing and unmappable-label handling."""

from types import SimpleNamespace

import numpy as np

from src.experiments.artifacts import ArtifactStore, RunIdentity
from src.experiments.baseline_run import (
    BaselineExperiment,
    ReplyMapper,
    map_label_response,
)
from src.experiments.responders import FirstOptionResponder


class Evidence:
    classes = ("card_payment_wrong_exchange_rate", "cash_withdrawal")


def test_reply_mapper_accepts_an_option_embedded_in_natural_language():
    mapper = ReplyMapper(Evidence(), lambda: None)

    prediction, method = mapper.map(
        "I meant card payment wrong exchange rate, please",
        Evidence.classes,
    )

    assert prediction == "card_payment_wrong_exchange_rate"
    assert method == "contained_label"


def test_direct_label_mapping_rejects_ambiguous_or_unknown_output():
    labels = ("card", "cash")

    assert map_label_response("cash", labels) == "cash"
    assert map_label_response("card or cash", labels) is None
    assert map_label_response("something else", labels) is None


class SelectionEvidence:
    classes = ("a", "b")
    calibration_labels = ("a", "b", "a", "b")
    calibration_queries = ("q0", "q1", "q2", "q3")
    calibration_row_ids = (10, 11, 12, 13)

    @staticmethod
    def calibration_probabilities():
        return np.asarray(
            [
                [0.90, 0.10],
                [0.40, 0.60],
                [0.55, 0.45],
                [0.20, 0.80],
            ]
        )


def test_b4_selected_scores_only_calibration_rows_and_records_sweep():
    experiment = object.__new__(BaselineExperiment)
    experiment.spec = SimpleNamespace(raw={"baselines": {"b4_alphas": [0.01, 0.10]}})
    evidence = SelectionEvidence()
    responder = FirstOptionResponder()

    selected, metadata = experiment._select_b4_alpha(
        evidence,
        responder,
        ReplyMapper(evidence, lambda: None),
    )

    assert selected in {0.01, 0.10}
    assert metadata["alpha_selection_split"] == "calibration"
    assert [row["alpha"] for row in metadata["alpha_selection_scores"]] == [
        0.01,
        0.10,
    ]


def test_b4_selected_resume_finds_completed_condition(tmp_path, monkeypatch):
    experiment = object.__new__(BaselineExperiment)
    experiment.project_root = tmp_path
    experiment.spec = SimpleNamespace(
        output_root="outputs",
        experiment_id="resume-test",
        raw={"baselines": {"b4_alphas": [0.01, 0.10]}},
    )
    experiment.dataset = "sample"
    experiment.classifier_type = "logistic"
    experiment.seed = 42
    experiment.method = "b4_selected"
    experiment.smoke = False
    experiment.use_openai = True
    experiment.direct_classifier_model = None

    store = ArtifactStore(tmp_path, experiment.spec)
    identity = RunIdentity(
        "sample",
        "logistic",
        42,
        "b4_selected",
        "selected-alpha-0.0100--openai_customer_agent--full",
    )
    run_dir = store.run_dir(identity)
    run_dir.mkdir(parents=True)
    (run_dir / "run_summary.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ArtifactStore, "assert_resume_compatible", lambda *_: None)

    assert experiment._existing_complete_run() == run_dir
