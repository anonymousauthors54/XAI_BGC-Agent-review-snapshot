"""Immutable, self-describing storage for research experiment artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .spec import ExperimentSpec

ACTIVE_WORKFLOW_NOTEBOOK = "notebooks/xai_bgc_end_to_end.ipynb"
NON_SEMANTIC_SOURCE_FILES = {
    ACTIVE_WORKFLOW_NOTEBOOK,
    # ArtifactStore records and validates provenance; it does not alter model
    # inference, dialogue decisions, or reported experiment outcomes.
    "src/experiments/artifacts.py",
    # Reporting computes tables from completed artifacts and is not part of
    # the inference protocol that produced those artifacts.
    "src/experiments/reporting.py",
    # This helper orchestrates notebook subprocesses and exports; it does not
    # implement the experiment decision path.
    "notebooks/e2e_helpers.py",
}


def _stable_source_bytes(path: Path) -> bytes:
    """Return source bytes while ignoring notebook execution state."""
    raw = path.read_bytes()
    if path.suffix != ".ipynb":
        return raw
    try:
        notebook = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(notebook, dict):
        return raw
    for cell in notebook.get("cells", []):
        if isinstance(cell, dict):
            # Jupyter mutates these fields on every execution; neither is
            # executable source and neither should invalidate resume.
            cell.pop("outputs", None)
            cell.pop("execution_count", None)
    return json.dumps(notebook, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest_named_files(root: Path, relative_files: list[str]) -> str:
    """Hash named files below ``root`` using the experiment digest format."""
    digest = hashlib.sha256()
    for relative_name in sorted(relative_files):
        path = root / relative_name
        if not path.is_file():
            raise FileNotFoundError(f"Source snapshot file not found: {path}")
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_stable_source_bytes(path))
        digest.update(b"\0")
    return digest.hexdigest()


def executable_source_digest_from_manifest(
    output_root: str | Path, manifest: dict[str, Any]
) -> str | None:
    """Return the resume-compatible source digest for old or new manifests.

    Older artifacts stored the notebook in ``source_sha256``.  Their snapshot
    is still sufficient to verify the executable files, so derive the new
    digest from that snapshot instead of forcing a completed condition to run
    again after a notebook-only orchestration edit.
    """
    recorded = manifest.get("executable_source_sha256")
    if recorded and manifest.get("executable_source_digest_version") == 2:
        return str(recorded)
    source_snapshot = manifest.get("source_snapshot")
    if not source_snapshot:
        source_sha256 = manifest.get("source_sha256")
        return str(source_sha256) if source_sha256 else None
    snapshot_root = Path(output_root) / str(source_snapshot)
    source_manifest_path = snapshot_root / "source_manifest.json"
    if not source_manifest_path.is_file():
        source_sha256 = manifest.get("source_sha256")
        return str(source_sha256) if source_sha256 else None
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    files = [
        str(relative)
        for relative in source_manifest.get("files", [])
        if Path(str(relative)).as_posix() not in NON_SEMANTIC_SOURCE_FILES
    ]
    return _digest_named_files(snapshot_root, files)


@dataclass(frozen=True)
class RunIdentity:
    """Coordinates that uniquely identify an experimental condition."""

    dataset: str
    classifier: str
    seed: int
    method: str
    condition: str = "default"


class ArtifactStore:
    """Create run directories without overwriting earlier evidence."""

    def __init__(self, project_root: str | Path, spec: ExperimentSpec) -> None:
        self.project_root = Path(project_root).resolve()
        output_root = Path(spec.output_root)
        if not output_root.is_absolute():
            output_root = self.project_root / output_root
        self.output_root = output_root
        self.spec = spec

    def run_dir(self, identity: RunIdentity) -> Path:
        """Return the canonical directory for one condition."""
        return (
            self.output_root
            / self.spec.experiment_id
            / identity.dataset
            / identity.classifier
            / f"seed-{identity.seed:05d}"
            / identity.method
            / identity.condition
        )

    def begin(
        self,
        identity: RunIdentity,
        *,
        resume: bool = False,
        extra_manifest: dict[str, Any] | None = None,
    ) -> Path:
        """Initialize one run and write its provenance manifest."""
        run_dir = self.run_dir(identity)
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists() and not resume:
            raise FileExistsError(
                f"Run already exists: {run_dir}. Use resume explicitly or "
                "choose a new experiment_id/condition."
            )
        if manifest_path.exists():
            self.assert_resume_compatible(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        if not manifest_path.exists():
            source_sha256, source_snapshot = self._snapshot_source()
            manifest = {
                "schema_version": 2,
                "experiment_id": self.spec.experiment_id,
                "project_version": self.spec.project_version,
                "spec_sha256": self.spec.digest,
                "identity": asdict(identity),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": self._git_commit(),
                "git_dirty": self._git_dirty(),
                "source_sha256": source_sha256,
                "executable_source_sha256": self._source_digest(
                    self._executable_source_files()
                ),
                "executable_source_digest_version": 2,
                "source_snapshot": str(source_snapshot.relative_to(self.output_root)),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "packages": self._package_versions(),
            }
            if extra_manifest:
                manifest["run"] = extra_manifest
            self.write_json(manifest_path, manifest)
        return run_dir

    def assert_resume_compatible(self, run_dir: str | Path) -> None:
        """Fail closed when a resume target belongs to another protocol.

        A matching directory name is not sufficient: both the YAML digest and
        the executable-source digest must match before an artifact is reused.
        """
        manifest_path = Path(run_dir) / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Resume manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("experiment_id") != self.spec.experiment_id:
            raise ValueError("Resume target belongs to a different experiment ID")
        if manifest.get("spec_sha256") != self.spec.digest:
            raise ValueError(
                "Resume target spec digest differs from the active experiment; "
                "use a new experiment_id"
            )
        current_source_sha256 = self._source_digest(self._executable_source_files())
        recorded_source_sha256 = executable_source_digest_from_manifest(
            self.output_root, manifest
        )
        if recorded_source_sha256 != current_source_sha256:
            raise ValueError(
                "Resume target executable-source digest differs from the current "
                "working tree; use a new experiment_id"
            )

    @staticmethod
    def write_json(path: str | Path, value: Any) -> None:
        """Atomically write JSON so interrupted runs do not leave partial files."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(value, stream, indent=2, sort_keys=True)
                stream.write("\n")
            Path(temporary_name).replace(destination)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise

    def _git_commit(self) -> str | None:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=self.project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or None

    def _git_dirty(self) -> bool:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=self.project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        return bool(result.stdout.strip())

    @staticmethod
    def _package_versions() -> dict[str, str | None]:
        packages = (
            "datasets",
            "mapie",
            "numpy",
            "openai",
            "pandas",
            "scikit-learn",
            "scipy",
            "sentence-transformers",
            "torch",
            "transformers",
        )
        versions: dict[str, str | None] = {}
        for package in packages:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        return versions

    def _snapshot_source(self) -> tuple[str, Path]:
        """Preserve source and workflow inputs behind a run, even if dirty.

        ``source_sha256`` identifies this complete provenance snapshot.  The
        separate ``executable_source_sha256`` field is the resume gate and
        deliberately excludes orchestration/reporting-only files.
        """
        source_files = self._source_files()
        fingerprint = self._source_digest(source_files)
        destination = (
            self.output_root
            / self.spec.experiment_id
            / "_source_snapshots"
            / fingerprint
        )
        complete_marker = destination / "SOURCE_SHA256"
        if not complete_marker.is_file():
            for source in source_files:
                relative = source.relative_to(self.project_root)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            self.write_json(
                destination / "source_manifest.json",
                {
                    "source_sha256": fingerprint,
                    "files": [
                        str(path.relative_to(self.project_root))
                        for path in source_files
                    ],
                },
            )
            complete_marker.write_text(f"{fingerprint}\n", encoding="utf-8")
        return fingerprint, destination

    def _source_digest(self, source_files: tuple[Path, ...]) -> str:
        """Hash the exact executable files included in a run snapshot."""
        relative_files = [
            path.relative_to(self.project_root).as_posix() for path in source_files
        ]
        return _digest_named_files(self.project_root, relative_files)

    @staticmethod
    def _source_bytes(path: Path) -> bytes:
        """Return stable source bytes while ignoring notebook execution output."""
        return _stable_source_bytes(path)

    def _executable_source_files(self) -> tuple[Path, ...]:
        """Return source files that can change experiment semantics.

        The active notebook remains in the provenance snapshot, but it is an
        orchestration layer: changing its resume flags, upload settings, or
        cell ordering must not invalidate completed experiment conditions.
        Its helper module remains executable experiment code and is included.
        """
        return tuple(
            path
            for path in self._source_files()
            if path.relative_to(self.project_root).as_posix()
            not in NON_SEMANTIC_SOURCE_FILES
        )

    def _source_files(self) -> tuple[Path, ...]:
        roots = ("src", "scripts", "config")
        suffixes = {".py", ".json", ".yaml", ".yml"}
        paths = {
            path
            for root in roots
            for path in (self.project_root / root).rglob("*")
            if path.is_file() and path.suffix in suffixes
        }
        # Snapshot only the active workflow notebook and helper so old
        # exploratory notebooks do not contaminate provenance.  The notebook
        # is retained for auditability, but is excluded from the semantic
        # resume digest by _executable_source_files().
        for relative in (
            "notebooks/xai_bgc_end_to_end.ipynb",
            "notebooks/e2e_helpers.py",
        ):
            path = self.project_root / relative
            if path.is_file():
                paths.add(path)
        for pattern in ("pyproject.toml", "environment.yml", "requirements*.txt"):
            paths.update(
                path for path in self.project_root.glob(pattern) if path.is_file()
            )
        return tuple(sorted(paths))
