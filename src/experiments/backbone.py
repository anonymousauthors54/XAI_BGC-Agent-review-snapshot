"""Leakage-free training and B1 evaluation for a versioned condition."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.hierarchy_loader import load_hierarchy_from_json
from src.data.data_loader import DataLoader
from src.models.classifier import IntentClassifier

from .artifacts import ArtifactStore, RunIdentity
from .calibration import (
    calibrate_node_thresholds,
    cross_fitted_probabilities,
    serialize_thresholds,
)
from .data import balanced_limit_indices, coverage_safe_limit, stratified_partition
from .embedding_cache import EmbeddingCache
from .metrics import classification_metrics
from .spec import ExperimentSpec


@dataclass(frozen=True)
class BackboneLimits:
    """Optional row limits for smoke runs."""

    train: int | None = None
    test: int | None = None

    @property
    def is_smoke(self) -> bool:
        return self.train is not None or self.test is not None


class BackboneExperiment:
    """Train one shared backbone and persist B1/calibration artifacts."""

    def __init__(
        self,
        *,
        project_root: str | Path,
        spec: ExperimentSpec,
        dataset: str,
        classifier_type: str,
        seed: int,
        limits: BackboneLimits | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.spec = spec
        self.dataset = dataset
        self.classifier_type = classifier_type
        self.seed = seed
        self.limits = limits or BackboneLimits()
        self._validate_coordinates()

    def run(self, *, resume: bool = False) -> Path:
        """Execute training, calibration, B1 evaluation, and persistence."""
        condition = "smoke" if self.limits.is_smoke else "full"
        identity = RunIdentity(
            dataset=self.dataset,
            classifier=self.classifier_type,
            seed=self.seed,
            method="b1",
            condition=condition,
        )
        store = ArtifactStore(self.project_root, self.spec)
        run_dir = store.run_dir(identity)
        summary_path = run_dir / "run_summary.json"
        if resume and summary_path.is_file():
            ArtifactStore(self.project_root, self.spec).assert_resume_compatible(
                run_dir
            )
            return run_dir

        data_protocol = self.spec.raw.get("data_protocol", {})
        oos_policy = str(
            data_protocol.get(
                "oos_policy",
                data_protocol.get(
                    "unseen_test_label_policy", "report_and_score_incorrect"
                ),
            )
        )
        # Training never includes CLINC OOS.  Evaluation follows the explicit
        # experiment policy so the loader and metric denominator cannot drift.
        filter_oos_test = oos_policy == "exclude_clinc_oos"
        loader = DataLoader(self.dataset)
        loaded = loader.load()
        train_texts, train_labels, _ = loader.get_split_data("train", filter_oos=True)
        _, raw_test_labels, _ = loader.get_split_data("test", filter_oos=False)
        test_texts, test_labels, _ = loader.get_split_data(
            "test", filter_oos=filter_oos_test
        )

        train_limit = coverage_safe_limit(
            train_labels,
            self.limits.train,
            minimum_per_class=2,
        )
        test_limit = coverage_safe_limit(
            test_labels,
            self.limits.test,
            minimum_per_class=1,
        )
        selected_train = balanced_limit_indices(
            train_labels,
            train_limit,
            seed=self.seed,
        )
        selected_test = balanced_limit_indices(
            test_labels,
            test_limit,
            seed=self.seed + 1,
        )
        train_texts = [train_texts[index] for index in selected_train]
        train_labels = [train_labels[index] for index in selected_train]
        test_texts = [test_texts[index] for index in selected_test]
        test_labels = [test_labels[index] for index in selected_test]

        calibration_fraction = float(
            self.spec.raw["data_protocol"]["calibration_fraction"]
        )
        partition = stratified_partition(
            train_labels,
            calibration_fraction=calibration_fraction,
            seed=self.seed,
        )
        if not partition.calibration_indices:
            raise ValueError("No calibration rows were produced")

        batch_size = int(self.spec.raw["model"]["batch_size"])
        timing: dict[str, float] = {"embedder_load_seconds": 0.0}
        embedder_holder: dict[str, Any] = {}

        def encode(texts):
            if "model" not in embedder_holder:
                from src.models.embeddings import SentenceEmbedder

                load_started = time.perf_counter()
                embedder_holder["model"] = SentenceEmbedder(
                    model_name=self.spec.embedding_model
                )
                timing["embedder_load_seconds"] += time.perf_counter() - load_started
            return embedder_holder["model"].get_embeddings_batch(
                list(texts),
                batch_size=batch_size,
                show_progress=True,
            )

        cache = EmbeddingCache(self.spec.embedding_cache_root(self.project_root))
        started = time.perf_counter()
        train_embeddings, train_cache_key, train_cache_hit = cache.get_or_compute(
            dataset=self.dataset,
            split="train-smoke" if self.limits.is_smoke else "train-full",
            revision=loader.config.revision,
            model_name=self.spec.embedding_model,
            texts=train_texts,
            encode=encode,
        )
        test_embeddings, test_cache_key, test_cache_hit = cache.get_or_compute(
            dataset=self.dataset,
            split="test-smoke" if self.limits.is_smoke else "test-full",
            revision=loader.config.revision,
            model_name=self.spec.embedding_model,
            texts=test_texts,
            encode=encode,
        )
        timing["embedding_seconds"] = time.perf_counter() - started

        fit_on_full_train = bool(data_protocol.get("fit_on_full_train", False))
        threshold_source = str(
            data_protocol.get("threshold_source", "train_calibration")
        )
        if threshold_source not in {
            "train_calibration",
            "train_cross_fit",
            "test_evaluation",
        }:
            raise ValueError(f"Unknown threshold_source: {threshold_source}")
        # The model used for calibration must not have seen calibration rows.
        threshold_fit_indices = np.asarray(partition.fit_indices, dtype=int)
        fit_indices = (
            np.arange(len(train_labels), dtype=int)
            if fit_on_full_train
            else threshold_fit_indices
        )
        calibration_indices = np.asarray(
            partition.calibration_indices,
            dtype=int,
        )
        started = time.perf_counter()

        def make_classifier() -> IntentClassifier:
            configured = self.spec.raw["model"].get("classifier_hyperparameters", {})
            parameters = dict(configured.get(self.classifier_type, {}))
            # sklearn defaults used for the canonical artifacts.
            if self.classifier_type == "logistic":
                parameters.setdefault(
                    "max_iter",
                    int(self.spec.raw["model"].get("logistic_max_iter", 1000)),
                )
            parameters["random_state"] = self.seed
            return IntentClassifier(self.classifier_type, **parameters)

        if threshold_source == "train_cross_fit":
            if not fit_on_full_train:
                raise ValueError(
                    "train_cross_fit requires fit_on_full_train=true for B1"
                )
            folds = int(data_protocol.get("cross_fit_folds", 5))
            # Out-of-fold scores make threshold fitting independent of both
            # test labels and the final full-training model's fitted rows.
            calibration_probabilities, calibration_classes = cross_fitted_probabilities(
                np.asarray(train_embeddings),
                train_labels,
                make_classifier,
                folds=folds,
                seed=self.seed,
            )
            threshold_fit_indices = np.arange(len(train_labels), dtype=int)
            calibration_indices = threshold_fit_indices
            threshold_classifier_probabilities = calibration_probabilities
        else:
            # Fit a disjoint calibration model for B2--B4 and clean BGC
            # Evaluation-split thresholds may be selected explicitly, but the
            # baseline evidence remains held out from the normal path.
            threshold_classifier = make_classifier()
            threshold_classifier.train(
                np.asarray(train_embeddings)[threshold_fit_indices],
                np.asarray(train_labels)[threshold_fit_indices],
            )
            calibration_probabilities = threshold_classifier.predict_proba(
                np.asarray(train_embeddings)[calibration_indices]
            )
            calibration_classes = tuple(
                str(value) for value in threshold_classifier.get_classes()
            )
            threshold_classifier_probabilities = calibration_probabilities

        if fit_on_full_train:
            # Preserve full-training B1 inference in a separate model.
            classifier = make_classifier()
            classifier.train(
                np.asarray(train_embeddings),
                np.asarray(train_labels),
            )
        else:
            classifier = threshold_classifier
        timing["fit_seconds"] = time.perf_counter() - started

        started = time.perf_counter()
        test_probabilities = classifier.predict_proba(np.asarray(test_embeddings))
        prediction_source = str(data_protocol.get("prediction_source", "model_predict"))
        if prediction_source == "model_predict":
            predictions = classifier.predict(np.asarray(test_embeddings))
        elif prediction_source == "probability_argmax":
            classes = np.asarray(classifier.get_classes())
            predictions = classes[np.argmax(test_probabilities, axis=1)]
        else:
            raise ValueError(
                "prediction_source must be 'model_predict' or 'probability_argmax'"
            )
        timing["inference_seconds"] = time.perf_counter() - started

        hierarchy_path = (
            self.project_root / "config/hierarchies" / f"{self.dataset}_hierarchy.json"
        )
        from src.models.ds_mass_function import DSMassFunction

        hierarchy = DSMassFunction.for_hierarchy(
            load_hierarchy_from_json(hierarchy_path)
        )
        minimum_threshold = float(
            self.spec.raw.get("calibration", {}).get("minimum_threshold", 0.01)
        )
        thresholds = calibrate_node_thresholds(
            test_probabilities
            if threshold_source == "test_evaluation"
            else threshold_classifier_probabilities,
            calibration_classes
            if threshold_source != "test_evaluation"
            else classifier.get_classes(),
            test_labels
            if threshold_source == "test_evaluation"
            else np.asarray(train_labels)[calibration_indices],
            hierarchy,
            minimum_threshold=minimum_threshold,
            objective=str(
                self.spec.raw.get("calibration", {}).get("objective", "binary_f1")
            ),
            tie_break=str(
                self.spec.raw.get("calibration", {}).get("tie_break", "higher")
            ),
        )
        training_classes = tuple(str(value) for value in classifier.get_classes())
        metrics = classification_metrics(
            test_labels,
            tuple(str(value) for value in predictions),
            training_labels=training_classes,
            unseen_test_label_policy=str(
                self.spec.raw["data_protocol"].get(
                    "unseen_test_label_policy", "report_and_score_incorrect"
                )
            ),
            report_seen_class_accuracy=bool(
                self.spec.raw["data_protocol"].get("report_seen_class_accuracy", True)
            ),
        )
        metrics.update(timing)

        fingerprints = {
            split: getattr(split_data, "_fingerprint", None)
            for split, split_data in loaded.items()
        }
        run_dir = store.begin(
            identity,
            resume=resume,
            extra_manifest={
                "dataset_source": loader.config.huggingface_path,
                "dataset_revision": loader.config.revision,
                "dataset_fingerprints": fingerprints,
                "fit_rows": len(fit_indices),
                "threshold_fit_rows": len(threshold_fit_indices),
                "calibration_rows": len(calibration_indices),
                "test_rows": len(test_labels),
                "test_rows_before_oos_filter": len(raw_test_labels),
                "oos_rows_excluded": len(raw_test_labels) - len(test_labels),
                "oos_policy": oos_policy,
                "unseen_test_label_policy": str(
                    data_protocol.get(
                        "unseen_test_label_policy", "report_and_score_incorrect"
                    )
                ),
                "oos_filter_applied": filter_oos_test,
                "fit_on_full_train": fit_on_full_train,
                "threshold_source": threshold_source,
                "cross_fit_folds": (
                    int(data_protocol.get("cross_fit_folds", 5))
                    if threshold_source == "train_cross_fit"
                    else None
                ),
                "threshold_objective": str(
                    self.spec.raw.get("calibration", {}).get("objective", "binary_f1")
                ),
                "threshold_tie_break": str(
                    self.spec.raw.get("calibration", {}).get("tie_break", "higher")
                ),
                "prediction_source": prediction_source,
                "calibration_missing_labels": list(
                    partition.calibration_missing_labels
                ),
                "minimum_threshold": minimum_threshold,
                "train_cache_key": train_cache_key,
                "test_cache_key": test_cache_key,
                "train_cache_hit": train_cache_hit,
                "test_cache_hit": test_cache_hit,
            },
        )

        classifier.save(run_dir / "model.pkl")
        if "model" in embedder_holder:
            embedder_holder["model"].save(run_dir / "embedder.json")
        else:
            store.write_json(
                run_dir / "embedder.json",
                {"model_name": self.spec.embedding_model, "device": None},
            )
        store.write_json(run_dir / "thresholds.json", serialize_thresholds(thresholds))
        # Downstream baselines must reuse probabilities from the disjoint
        # calibration model, not recompute them with the full B1 model.
        np.save(run_dir / "calibration_probabilities.npy", calibration_probabilities)
        store.write_json(run_dir / "metrics.json", metrics)

        confidence = test_probabilities.max(axis=1)
        prediction_frame = pd.DataFrame(
            {
                "row_id": selected_test,
                "query": test_texts,
                "true_intent": test_labels,
                "predicted_intent": [str(value) for value in predictions],
                "confidence": confidence,
                "correct": np.asarray(predictions) == np.asarray(test_labels),
                "seen_in_training": [
                    label in training_classes for label in test_labels
                ],
            }
        )
        prediction_frame.to_csv(run_dir / "predictions.csv", index=False)
        store.write_json(
            summary_path,
            {
                "status": "complete",
                "identity": {
                    "dataset": self.dataset,
                    "classifier": self.classifier_type,
                    "seed": self.seed,
                    "method": "b1",
                    "condition": condition,
                },
                "metrics": metrics,
                "artifacts": {
                    "model": "model.pkl",
                    "embedder": "embedder.json",
                    "calibration_probabilities": "calibration_probabilities.npy",
                    "thresholds": "thresholds.json",
                    "predictions": "predictions.csv",
                },
            },
        )
        return run_dir

    def _validate_coordinates(self) -> None:
        if self.dataset not in self.spec.datasets:
            raise ValueError(f"Dataset {self.dataset!r} is not enabled by the spec")
        if self.classifier_type not in self.spec.classifiers:
            raise ValueError(
                f"Classifier {self.classifier_type!r} is not enabled by the spec"
            )
        if self.seed not in self.spec.random_seeds:
            raise ValueError(f"Seed {self.seed} is not enabled by the spec")
