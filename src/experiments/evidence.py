"""Load shared B1 evidence for downstream baselines and hybrid conditions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.data_loader import DataLoader
from src.models.classifier import IntentClassifier

from .artifacts import ArtifactStore, RunIdentity
from .data import balanced_limit_indices, coverage_safe_limit, stratified_partition
from .embedding_cache import EmbeddingCache
from .spec import ExperimentSpec


@dataclass(frozen=True)
class BackboneEvidence:
    """Classifier, held-out calibration evidence, and aligned test evidence."""

    run_dir: Path
    manifest: dict
    predictions: pd.DataFrame
    classifier: IntentClassifier
    calibration_embeddings: np.ndarray
    calibration_labels: tuple[str, ...]
    calibration_queries: tuple[str, ...]
    calibration_row_ids: tuple[int, ...]
    calibration_probabilities_matrix: np.ndarray
    test_embeddings: np.ndarray

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.classifier.get_classes())

    def calibration_probabilities(self) -> np.ndarray:
        """Return probabilities from the disjoint calibration-fit model."""
        return np.asarray(self.calibration_probabilities_matrix)

    def test_probabilities(self) -> np.ndarray:
        return self.classifier.predict_proba(np.asarray(self.test_embeddings))


def load_backbone_evidence(
    *,
    project_root: str | Path,
    spec: ExperimentSpec,
    dataset: str,
    classifier_type: str,
    seed: int,
    smoke: bool,
    backbone_artifact_dir: str | Path | None = None,
    backbone_cache_root: str | Path | None = None,
) -> BackboneEvidence:
    """Reconstruct disjoint calibration evidence from a complete B1 run."""
    root = Path(project_root).resolve()
    store = ArtifactStore(root, spec)
    external_backbone = backbone_artifact_dir is not None
    if external_backbone:
        if smoke:
            raise ValueError("External B1 artifacts must be full-run artifacts")
        run_dir = Path(backbone_artifact_dir).expanduser().resolve()
    else:
        run_dir = store.run_dir(
            RunIdentity(
                dataset,
                classifier_type,
                seed,
                "b1",
                "smoke" if smoke else "full",
            )
        )
    if not (run_dir / "run_summary.json").is_file():
        raise FileNotFoundError(f"Complete B1 backbone is required first: {run_dir}")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if external_backbone:
        _validate_external_backbone_manifest(
            manifest,
            run_dir=run_dir,
            dataset=dataset,
            classifier_type=classifier_type,
            seed=seed,
        )
    else:
        # Downstream methods must never consume a B1 artifact from another
        # source revision, even when the caller is not itself using resume.
        store.assert_resume_compatible(run_dir)
        if manifest["spec_sha256"] != spec.digest:
            raise ValueError(
                "B1 artifact spec digest differs from the active experiment"
            )
    predictions = pd.read_csv(run_dir / "predictions.csv")
    if "row_id" not in predictions or predictions["row_id"].duplicated().any():
        raise ValueError("B1 predictions must contain unique row_id values")
    classifier = IntentClassifier.from_pretrained(
        run_dir / "model.pkl",
        classifier_type=classifier_type,
    )
    if external_backbone:
        _validate_external_classifier(classifier, spec, classifier_type, seed)

    loader = DataLoader(dataset)
    loader.load()
    manifest_run = manifest.get("run", {})
    if manifest_run.get("dataset_revision") not in {None, loader.config.revision}:
        raise ValueError("External B1 dataset revision differs from the active data")
    # Reconstruct the same training inventory as B1.  Test rows are already
    # persisted in the B1 evidence, so only the training partition is needed.
    train_texts, train_labels, _ = loader.get_split_data("train", filter_oos=True)
    requested_train = 500 if smoke else None
    train_limit = coverage_safe_limit(
        train_labels,
        requested_train,
        minimum_per_class=2,
    )
    selected_train = balanced_limit_indices(train_labels, train_limit, seed=seed)
    limited_texts = [train_texts[index] for index in selected_train]
    limited_labels = [train_labels[index] for index in selected_train]
    partition = stratified_partition(
        limited_labels,
        calibration_fraction=float(spec.raw["data_protocol"]["calibration_fraction"]),
        seed=seed,
    )
    calibration_indices = np.asarray(partition.calibration_indices, dtype=int)
    cache_root = (
        Path(backbone_cache_root).expanduser().resolve()
        if backbone_cache_root is not None
        else spec.embedding_cache_root(root)
    )
    if external_backbone and backbone_cache_root is None:
        raise ValueError("External B1 artifacts require --backbone-cache-root")
    cache = EmbeddingCache(cache_root)
    train_embeddings = cache.load(dataset, manifest["run"]["train_cache_key"])
    test_embeddings = cache.load(dataset, manifest["run"]["test_cache_key"])
    calibration_probabilities = np.load(run_dir / "calibration_probabilities.npy")
    is_cross_fit = manifest.get("run", {}).get("threshold_source") == "train_cross_fit"
    if is_cross_fit:
        # Cross-fitting produces one out-of-fold score for every selected row.
        calibration_indices = np.arange(len(limited_labels), dtype=int)
    expected_shape = (len(calibration_indices), len(classifier.get_classes()))
    if calibration_probabilities.shape != expected_shape:
        raise ValueError(
            "Persisted calibration probabilities do not match calibration rows "
            f"and classifier classes: {calibration_probabilities.shape} != "
            f"{expected_shape}"
        )
    return BackboneEvidence(
        run_dir=run_dir,
        manifest=manifest,
        predictions=predictions,
        classifier=classifier,
        calibration_embeddings=np.asarray(train_embeddings)[calibration_indices],
        calibration_labels=tuple(
            limited_labels[index] for index in calibration_indices
        ),
        calibration_queries=tuple(
            limited_texts[index] for index in calibration_indices
        ),
        calibration_row_ids=tuple(
            selected_train[index] for index in calibration_indices
        ),
        calibration_probabilities_matrix=calibration_probabilities,
        test_embeddings=test_embeddings,
    )


def _validate_external_backbone_manifest(
    manifest: dict,
    *,
    run_dir: Path,
    dataset: str,
    classifier_type: str,
    seed: int,
) -> None:
    """Validate an immutable archived B1 before using it as external evidence."""
    identity = manifest.get("identity", {})
    expected = {
        "dataset": dataset,
        "classifier": classifier_type,
        "seed": seed,
        "method": "b1",
        "condition": "full",
    }
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError(f"External B1 identity mismatch: {identity}")
    required = (
        "manifest.json",
        "run_summary.json",
        "predictions.csv",
        "model.pkl",
        "thresholds.json",
        "calibration_probabilities.npy",
        "embedder.json",
    )
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"External B1 artifact is incomplete; missing: {', '.join(missing)}"
        )
    source_snapshot = manifest.get("source_snapshot")
    if not source_snapshot:
        raise ValueError("External B1 manifest has no source snapshot")
    # A full-run directory is .../<experiment>/<dataset>/<classifier>/<seed>/b1/full.
    archived_output_root = run_dir.parents[5]
    snapshot_root = archived_output_root / str(source_snapshot)
    source_hash = snapshot_root / "SOURCE_SHA256"
    if not snapshot_root.is_dir() or not source_hash.is_file():
        raise FileNotFoundError(
            f"External B1 source snapshot is unavailable: {snapshot_root}"
        )
    recorded_source = str(manifest.get("source_sha256", ""))
    snapshot_source = source_hash.read_text(encoding="utf-8").strip()
    if not recorded_source or recorded_source != snapshot_source:
        raise ValueError("External B1 source snapshot digest does not match manifest")


def _validate_external_classifier(
    classifier: IntentClassifier,
    spec: ExperimentSpec,
    classifier_type: str,
    seed: int,
) -> None:
    """Check that an archived model has the active B1 effective parameters."""
    configured = dict(
        spec.raw.get("model", {})
        .get("classifier_hyperparameters", {})
        .get(classifier_type, {})
    )
    if classifier_type == "logistic":
        configured.setdefault(
            "max_iter", int(spec.raw["model"].get("logistic_max_iter", 1000))
        )
    configured["random_state"] = seed
    model = classifier.model
    if not hasattr(model, "get_params"):
        raise TypeError("External B1 classifier does not expose sklearn parameters")
    params = model.get_params()
    mismatches = {
        key: (params.get(key), value)
        for key, value in configured.items()
        if params.get(key) != value
    }
    if mismatches:
        raise ValueError(f"External B1 classifier parameters differ: {mismatches}")
