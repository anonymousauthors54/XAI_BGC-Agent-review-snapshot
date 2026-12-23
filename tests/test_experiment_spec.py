"""Test active experiment specifications and their integrity contract."""

from pathlib import Path

import pytest
import yaml

from src.experiments import load_experiment_spec


def test_final_experiment_spec_is_valid_and_stable():
    project_root = Path(__file__).resolve().parents[1]
    spec = load_experiment_spec(project_root / "config/experiments/final.yaml")

    assert spec.project_version == "final"
    assert spec.datasets == (
        "banking77",
        "clinc150",
        "snips",
        "atis",
        "topv2",
    )
    assert "hcd" in spec.combination_rules
    assert spec.classifiers == ("logistic", "rbf_svm")
    assert spec.random_seeds == (42,)
    assert "b5_clarification_k1" in spec.methods
    assert "b5_clarification_k5" in spec.methods
    assert spec.raw["model"]["logistic_max_iter"] == 1000
    assert spec.raw["hybrid"]["topology_semantics"] == "bgc_agent"
    assert spec.raw["data_protocol"]["threshold_source"] == "train_cross_fit"
    assert spec.raw["data_protocol"]["cross_fit_folds"] == 5
    assert spec.raw["data_protocol"]["oos_policy"] == "exclude_clinc_oos"
    assert (
        spec.raw["data_protocol"]["unseen_test_label_policy"]
        == spec.raw["data_protocol"]["oos_policy"]
    )
    assert spec.raw["calibration"]["allow_non_committing_cell"] is False
    assert "mean_latency_ms" in spec.raw["metrics"]["report"]
    assert "latency_ms" not in spec.raw["metrics"]["report"]
    assert spec.raw["llm"]["simulated_user_model"] == "gpt-4.1-nano"
    assert spec.raw["llm"]["response_naturalizer_model"] == ("gpt-5-nano-2025-08-07")
    assert spec.raw["llm"]["direct_classifier_model"] == ("gpt-4o-mini-2024-07-18")
    assert spec.raw["llm"]["simulated_user_pilot_models"] == ["gpt-4.1-nano"]
    assert len(spec.digest) == 64


def test_experiment_spec_rejects_conflicting_oos_policies(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    source = yaml.safe_load(
        (project_root / "config/experiments/final.yaml").read_text(encoding="utf-8")
    )
    source["data_protocol"]["unseen_test_label_policy"] = "report_and_score_incorrect"
    candidate = tmp_path / "conflicting.yaml"
    candidate.write_text(yaml.safe_dump(source), encoding="utf-8")

    with pytest.raises(ValueError, match="oos_policy and unseen_test_label_policy"):
        load_experiment_spec(candidate)
