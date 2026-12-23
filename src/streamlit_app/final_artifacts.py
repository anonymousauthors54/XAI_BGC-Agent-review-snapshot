"""Locate validated seed-42 artifacts produced by the final research pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FinalArtifactPaths:
    """Paths required to serve one final BGC dataset/classifier condition."""

    run_dir: Path
    model: Path
    thresholds: Path
    embedder: Path
    manifest: Path


def find_final_artifacts(
    output_root: str | Path,
    *,
    dataset: str,
    classifier: str = "rbf_svm",
    seed: int = 42,
    allow_smoke: bool = False,
    expected_experiment_id: str | None = None,
    expected_spec_sha256: str | None = None,
) -> FinalArtifactPaths | None:
    """Return a validated full-run artifact set, or ``None`` if unavailable.

    Smoke artifacts are excluded unless explicitly requested so the deployed
    application cannot silently serve a 100-row development model as research
    output. The manifest identity is checked before any model is loaded.
    """
    b1_root = (
        Path(output_root)
        / str(dataset)
        / str(classifier)
        / f"seed-{int(seed):05d}"
        / "b1"
    )
    if not b1_root.is_dir():
        return None

    candidates = sorted(path for path in b1_root.iterdir() if path.is_dir())
    for run_dir in candidates:
        if not allow_smoke and "smoke" in run_dir.name.lower():
            continue
        model = run_dir / "model.pkl"
        thresholds = run_dir / "thresholds.json"
        embedder = run_dir / "embedder.json"
        manifest_path = run_dir / "manifest.json"
        metrics_path = run_dir / "metrics.json"
        predictions_path = run_dir / "predictions.csv"
        summary_path = run_dir / "run_summary.json"
        if not all(
            path.is_file()
            for path in (
                model,
                thresholds,
                embedder,
                manifest_path,
                metrics_path,
                predictions_path,
                summary_path,
            )
        ):
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            threshold_values = json.loads(thresholds.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            not isinstance(metrics, dict)
            or summary.get("status") != "complete"
            or not isinstance(threshold_values, dict)
            or len(str(manifest.get("spec_sha256", ""))) != 64
            or len(str(manifest.get("source_sha256", ""))) != 64
        ):
            continue
        if (
            expected_experiment_id is not None
            and manifest.get("experiment_id") != expected_experiment_id
        ):
            continue
        if (
            expected_spec_sha256 is not None
            and manifest.get("spec_sha256") != expected_spec_sha256
        ):
            continue
        identity = manifest.get("identity", {})
        try:
            identity_matches = int(identity.get("seed", -1)) == int(seed)
        except (TypeError, ValueError):
            identity_matches = False
        if (
            manifest.get("project_version") != "final"
            or identity.get("dataset") != dataset
            or identity.get("classifier") != classifier
            or not identity_matches
            or identity.get("method") != "b1"
        ):
            continue
        return FinalArtifactPaths(
            run_dir=run_dir,
            model=model,
            thresholds=thresholds,
            embedder=embedder,
            manifest=manifest_path,
        )
    return None
