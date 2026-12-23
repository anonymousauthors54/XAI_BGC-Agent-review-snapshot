"""Validated configuration contract for versioned benchmark runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from src.data.dataset_config import SUPPORTED_DATASETS
from src.hybrid.combination import COMBINATION_RULES

SUPPORTED_CLASSIFIERS = frozenset({"logistic", "linear_svm", "rbf_svm", "svm"})
SUPPORTED_METHODS = frozenset(
    {
        "b1",
        "b2",
        "b3",
        "b4",
        "b4_selected",
        "b5",
        "b5_top3",
        "b5_clarification_k1",
        "b5_clarification_k5",
        "bgc_k1",
        "bgc_k5",
    }
)
SUPPORTED_QUESTION_POLICIES = frozenset({"hierarchy", "flat_top_k"})
SUPPORTED_UNSEEN_TEST_LABEL_POLICIES = frozenset(
    {"report_and_score_incorrect", "exclude_clinc_oos"}
)


@dataclass(frozen=True)
class ExperimentSpec:
    """Stable subset of the YAML experiment definition used by runners."""

    schema_version: int
    experiment_id: str
    project_version: str
    output_root: str
    datasets: tuple[str, ...]
    classifiers: tuple[str, ...]
    random_seeds: tuple[int, ...]
    methods: tuple[str, ...]
    combination_rules: tuple[str, ...]
    embedding_model: str
    raw: dict[str, Any]

    @property
    def digest(self) -> str:
        """Return a deterministic digest of the complete source definition."""
        payload = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return the parsed spec plus its stable digest."""
        value = asdict(self)
        value["digest"] = self.digest
        return value

    def embedding_cache_root(self, project_root: str | Path) -> Path:
        """Resolve the cross-version, content-addressed embedding cache."""
        configured = Path(str(self.raw["model"]["embedding_cache"]))
        return (
            configured if configured.is_absolute() else Path(project_root) / configured
        )


def load_experiment_spec(path: str | Path) -> ExperimentSpec:
    """Load and validate an experiment definition."""
    spec_path = Path(path)
    with spec_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise TypeError("Experiment spec must be a YAML mapping")

    required = {
        "schema_version",
        "experiment_id",
        "project_version",
        "output_root",
        "datasets",
        "classifiers",
        "random_seeds",
        "methods",
        "hybrid",
        "model",
    }
    missing = required.difference(raw)
    if missing:
        raise ValueError(f"Experiment spec is missing keys: {sorted(missing)}")

    datasets = _unique_tuple(raw["datasets"], "datasets")
    unsupported = set(datasets).difference(SUPPORTED_DATASETS)
    if unsupported:
        raise ValueError(f"Unsupported datasets: {sorted(unsupported)}")

    rules = _unique_tuple(raw["hybrid"]["combination_rules"], "combination rules")
    unknown_rules = set(rules).difference(COMBINATION_RULES)
    if unknown_rules:
        raise ValueError(f"Unknown combination rules: {sorted(unknown_rules)}")

    seeds = tuple(int(seed) for seed in raw["random_seeds"])
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("random_seeds must be a non-empty unique sequence")
    if not raw["model"].get("embedding_cache"):
        raise ValueError("model.embedding_cache must be configured")

    data_protocol = raw.get("data_protocol", {})
    if not isinstance(data_protocol, dict):
        raise TypeError("data_protocol must be configured as a mapping")
    unseen_test_label_policy = str(
        data_protocol.get("unseen_test_label_policy", "report_and_score_incorrect")
    )
    if unseen_test_label_policy not in SUPPORTED_UNSEEN_TEST_LABEL_POLICIES:
        raise ValueError(
            f"Unknown unseen_test_label_policy: {unseen_test_label_policy}"
        )
    # Keep the data-loading and metric-scoring descriptions synchronized.  A
    # mismatch would silently change the evaluation denominator mid-pipeline.
    oos_policy = str(data_protocol.get("oos_policy", unseen_test_label_policy))
    if oos_policy not in SUPPORTED_UNSEEN_TEST_LABEL_POLICIES:
        raise ValueError(f"Unknown oos_policy: {oos_policy}")
    if oos_policy != unseen_test_label_policy:
        raise ValueError(
            "oos_policy and unseen_test_label_policy must agree; "
            f"got {oos_policy!r} and {unseen_test_label_policy!r}"
        )
    threshold_source = str(data_protocol.get("threshold_source", "train_calibration"))
    if threshold_source not in {
        "train_calibration",
        "train_cross_fit",
        "test_evaluation",
    }:
        raise ValueError(f"Unknown threshold_source: {threshold_source}")
    if threshold_source == "train_cross_fit":
        cross_fit_folds = int(data_protocol.get("cross_fit_folds", 0))
        if cross_fit_folds < 2:
            raise ValueError("train_cross_fit requires at least two cross-fit folds")

    llm = raw.get("llm")
    required_llm = {
        "simulated_user_model",
        "simulated_user_pilot_models",
        "response_naturalizer_model",
        "response_naturalizer_pilot_models",
        "direct_classifier_model",
        "temperature",
        "simulated_user_max_output_tokens",
        "rate_limit_delay_seconds",
        "max_retries",
        "request_timeout_seconds",
        "response_cache",
    }
    if not isinstance(llm, dict):
        raise TypeError("llm must be configured as a mapping")
    missing_llm = required_llm.difference(llm)
    if missing_llm:
        raise ValueError(f"llm is missing keys: {sorted(missing_llm)}")
    pilot_models = _unique_tuple(
        llm["simulated_user_pilot_models"],
        "simulated_user_pilot_models",
    )
    if str(llm["simulated_user_model"]) not in pilot_models:
        raise ValueError("simulated_user_pilot_models must include the canonical model")
    naturalizer_pilot_models = _unique_tuple(
        llm["response_naturalizer_pilot_models"],
        "response_naturalizer_pilot_models",
    )
    if str(llm["response_naturalizer_model"]) not in naturalizer_pilot_models:
        raise ValueError(
            "response_naturalizer_pilot_models must include the configured model"
        )
    if int(llm["simulated_user_max_output_tokens"]) <= 0:
        raise ValueError("simulated_user_max_output_tokens must be positive")
    if float(llm["rate_limit_delay_seconds"]) < 0:
        raise ValueError("rate_limit_delay_seconds must be non-negative")
    if int(llm["max_retries"]) < 0:
        raise ValueError("max_retries must be non-negative")
    if float(llm["request_timeout_seconds"]) <= 0:
        raise ValueError("request_timeout_seconds must be positive")

    classifiers = _unique_tuple(raw["classifiers"], "classifiers")
    unsupported_classifiers = set(classifiers).difference(SUPPORTED_CLASSIFIERS)
    if unsupported_classifiers:
        raise ValueError(f"Unsupported classifiers: {sorted(unsupported_classifiers)}")

    methods = _unique_tuple(raw["methods"], "methods")
    unsupported_methods = set(methods).difference(SUPPORTED_METHODS)
    if unsupported_methods:
        raise ValueError(f"Unsupported methods: {sorted(unsupported_methods)}")

    hybrid = raw["hybrid"]
    if not isinstance(hybrid, dict):
        raise TypeError("hybrid must be configured as a mapping")
    turn_budgets = hybrid.get("turn_budgets", [1, 5])
    if (
        not isinstance(turn_budgets, list)
        or not turn_budgets
        or any(int(value) < 0 for value in turn_budgets)
    ):
        raise ValueError(
            "hybrid.turn_budgets must be a non-empty list of non-negative integers"
        )
    policies = hybrid.get("question_policies", ["hierarchy"])
    if not isinstance(policies, list) or not policies:
        raise ValueError("hybrid.question_policies must be a non-empty list")
    unknown_policies = set(map(str, policies)).difference(SUPPORTED_QUESTION_POLICIES)
    if unknown_policies:
        raise ValueError(f"Unsupported question policies: {sorted(unknown_policies)}")
    if int(hybrid.get("max_options", 3)) < 2:
        raise ValueError("hybrid.max_options must be at least 2")
    if hybrid.get("option_order", "deterministic") not in {
        "deterministic",
        "seeded_random",
    }:
        raise ValueError("hybrid.option_order must be deterministic or seeded_random")
    if hybrid.get("option_rendering", "separate") not in {"separate", "embedded"}:
        raise ValueError("hybrid.option_rendering must be separate or embedded")

    return ExperimentSpec(
        schema_version=int(raw["schema_version"]),
        experiment_id=str(raw["experiment_id"]),
        project_version=str(raw["project_version"]),
        output_root=str(raw["output_root"]),
        datasets=datasets,
        classifiers=classifiers,
        random_seeds=seeds,
        methods=methods,
        combination_rules=rules,
        embedding_model=str(raw["model"]["embedding_model"]),
        raw=raw,
    )


def _unique_tuple(values: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{field_name} must be a non-empty YAML sequence")
    converted = tuple(str(value) for value in values)
    if len(converted) != len(set(converted)):
        raise ValueError(f"{field_name} must not contain duplicates")
    return converted
