"""Test immutable run artifacts and fail-closed resume checks."""

import json
from pathlib import Path

import pytest

from src.experiments import ArtifactStore, RunIdentity, load_experiment_spec
from src.experiments.evidence import _validate_external_backbone_manifest


def test_artifact_store_is_versioned_and_refuses_overwrite(tmp_path):
    project_root = tmp_path / "project"
    project_root.mkdir()
    spec_source = Path(__file__).resolve().parents[1] / "config/experiments/final.yaml"
    spec = load_experiment_spec(spec_source)
    spec.raw["output_root"] = str(tmp_path / "runs")
    object.__setattr__(spec, "output_root", str(tmp_path / "runs"))
    store = ArtifactStore(project_root, spec)
    identity = RunIdentity("snips", "logistic", 42, "bgc_k1", "hcd")

    run_dir = store.begin(identity, extra_manifest={"smoke": True})
    manifest = json.loads((run_dir / "manifest.json").read_text())

    assert manifest["identity"]["condition"] == "hcd"
    assert manifest["run"] == {"smoke": True}
    assert manifest["spec_sha256"] == spec.digest
    with pytest.raises(FileExistsError):
        store.begin(identity)
    assert store.begin(identity, resume=True) == run_dir


def test_resume_rejects_changed_spec_digest(tmp_path):
    project_root = tmp_path / "project"
    project_root.mkdir()
    spec_source = Path(__file__).resolve().parents[1] / "config/experiments/final.yaml"
    spec = load_experiment_spec(spec_source)
    spec.raw["output_root"] = str(tmp_path / "runs")
    object.__setattr__(spec, "output_root", str(tmp_path / "runs"))
    store = ArtifactStore(project_root, spec)
    identity = RunIdentity("snips", "logistic", 42, "b1", "smoke")
    run_dir = store.begin(identity, extra_manifest={"smoke": True})

    spec.raw["project_version"] = "changed-after-run"
    with pytest.raises(ValueError, match="spec digest"):
        ArtifactStore(project_root, spec).assert_resume_compatible(run_dir)


def test_source_snapshot_includes_active_end_to_end_notebook(tmp_path):
    project_root = tmp_path / "project"
    (project_root / "notebooks").mkdir(parents=True)
    notebook_path = project_root / "notebooks/xai_bgc_end_to_end.ipynb"
    notebook_path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": ["x = 1\n"],
                        "execution_count": 1,
                        "outputs": [{"output_type": "stream", "text": ["1\n"]}],
                    }
                ],
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    (project_root / "notebooks/e2e_helpers.py").write_text(
        "# helper\n", encoding="utf-8"
    )
    spec_source = Path(__file__).resolve().parents[1] / "config/experiments/final.yaml"
    spec = load_experiment_spec(spec_source)
    spec.raw["output_root"] = str(tmp_path / "runs")
    object.__setattr__(spec, "output_root", str(tmp_path / "runs"))

    store = ArtifactStore(project_root, spec)
    digest_before = store._source_digest((notebook_path,))
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    notebook["cells"][0]["outputs"][0]["text"] = ["2\n"]
    notebook["cells"][0]["execution_count"] = 2
    notebook_path.write_text(json.dumps(notebook), encoding="utf-8")
    digest_after = store._source_digest((notebook_path,))
    assert digest_after == digest_before

    run_dir = store.begin(RunIdentity("snips", "logistic", 42, "b1", "full"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["executable_source_sha256"] == store._source_digest(
        store._executable_source_files()
    )
    manifest_path = next(
        (run_dir.parent.parent.parent.parent.parent / "_source_snapshots").glob(
            "*/source_manifest.json"
        )
    )
    files = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]

    assert "notebooks/xai_bgc_end_to_end.ipynb" in files
    assert "notebooks/e2e_helpers.py" in files


def test_notebook_only_orchestration_change_does_not_block_resume(tmp_path):
    project_root = tmp_path / "project"
    notebooks = project_root / "notebooks"
    notebooks.mkdir(parents=True)
    notebook_path = notebooks / "xai_bgc_end_to_end.ipynb"
    notebook_path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": ['RESUME_FLAG = ["--resume"]\n'],
                    }
                ],
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    (notebooks / "e2e_helpers.py").write_text("# helper\n", encoding="utf-8")
    spec_source = Path(__file__).resolve().parents[1] / "config/experiments/final.yaml"
    spec = load_experiment_spec(spec_source)
    spec.raw["output_root"] = str(tmp_path / "runs")
    object.__setattr__(spec, "output_root", str(tmp_path / "runs"))
    store = ArtifactStore(project_root, spec)
    identity = RunIdentity("snips", "logistic", 42, "b1", "full")
    run_dir = store.begin(identity)

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    notebook["cells"][0]["source"] = ["PILOT = True\n"]
    notebook_path.write_text(json.dumps(notebook), encoding="utf-8")

    assert store.begin(identity, resume=True) == run_dir


def test_executable_experiment_change_still_blocks_resume(tmp_path):
    project_root = tmp_path / "project"
    notebooks = project_root / "notebooks"
    notebooks.mkdir(parents=True)
    source_dir = project_root / "src"
    source_dir.mkdir()
    notebook_path = notebooks / "xai_bgc_end_to_end.ipynb"
    notebook_path.write_text(
        json.dumps({"cells": [], "nbformat": 4, "nbformat_minor": 5}),
        encoding="utf-8",
    )
    experiment_path = source_dir / "experiment_logic.py"
    experiment_path.write_text("VALUE = 1\n", encoding="utf-8")
    spec_source = Path(__file__).resolve().parents[1] / "config/experiments/final.yaml"
    spec = load_experiment_spec(spec_source)
    spec.raw["output_root"] = str(tmp_path / "runs")
    object.__setattr__(spec, "output_root", str(tmp_path / "runs"))
    store = ArtifactStore(project_root, spec)
    run_dir = store.begin(RunIdentity("snips", "logistic", 42, "b1", "full"))

    experiment_path.write_text("VALUE = 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="executable-source digest"):
        store.assert_resume_compatible(run_dir)


def test_external_backbone_manifest_is_validated_without_rewriting(tmp_path):
    run_dir = (
        tmp_path / "historical" / "snips" / "logistic" / "seed-00042" / "b1" / "full"
    )
    run_dir.mkdir(parents=True)
    for name in (
        "manifest.json",
        "run_summary.json",
        "predictions.csv",
        "model.pkl",
        "thresholds.json",
        "calibration_probabilities.npy",
        "embedder.json",
    ):
        (run_dir / name).write_text("{}", encoding="utf-8")
    snapshot = tmp_path / "historical" / "_source_snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "SOURCE_SHA256").write_text("abc123\n", encoding="utf-8")
    manifest = {
        "source_snapshot": "historical/_source_snapshots/abc123",
        "source_sha256": "abc123",
        "identity": {
            "dataset": "snips",
            "classifier": "logistic",
            "seed": 42,
            "method": "b1",
            "condition": "full",
        },
    }

    _validate_external_backbone_manifest(
        manifest,
        run_dir=run_dir,
        dataset="snips",
        classifier_type="logistic",
        seed=42,
    )
    assert (run_dir / "manifest.json").read_text(encoding="utf-8") == "{}"
