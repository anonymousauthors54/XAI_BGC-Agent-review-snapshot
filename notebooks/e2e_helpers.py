"""Helper utilities for ``notebooks/xai_bgc_end_to_end.ipynb``.

This module keeps the end-to-end notebook readable. It does not implement any
belief, hierarchy, threshold, or evidence-combination logic:
``src.models.ds_mass_function.DSMassFunction`` remains the decision engine.
The helpers only orchestrate runners, then load, check, and render immutable
artifacts.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.reporting import (
    RunRecord,
    discover_runs,
    is_primary_record,
)
from src.experiments.spec import ExperimentSpec
from src.experiments.statistics import (
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_difference,
)

# ---------------------------------------------------------------------------
# Subprocess orchestration
# ---------------------------------------------------------------------------


def run_cli(
    args: Sequence[str],
    *,
    cwd: Path | str = PROJECT_ROOT,
    env: dict[str, str] | None = None,
    check: bool = True,
    echo: bool = True,
    log_path: Path | str | None = None,
) -> int:
    """Run one command, stream output, and optionally retain a durable log.

    ``args`` is passed straight to :func:`subprocess.Popen`; the first element is
    normally ``sys.executable`` so the active ``dsagent`` interpreter is used.
    When ``log_path`` is supplied, the command, combined stdout/stderr, and exit
    code are written there as well as streamed to the notebook. This preserves
    the actionable API error when a long resumable matrix condition fails.
    Raises :class:`RuntimeError` on a non-zero exit code when ``check`` is set.
    """
    merged_env = {**os.environ, **(env or {})}
    printable = " ".join(str(a) for a in args)
    log_handle = None
    if log_path is not None:
        destination = Path(log_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        log_handle = destination.open("w", encoding="utf-8")

    def emit(message: str) -> None:
        """Mirror runner output to the notebook and condition-specific log."""
        if echo:
            print(message, end="", flush=True)
        if log_handle is not None:
            log_handle.write(message)
            log_handle.flush()

    try:
        emit(f"$ {printable}\n\n")
        process = subprocess.Popen(
            [str(a) for a in args],
            cwd=str(cwd),
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            emit(line)
        code = process.wait()
        emit(f"\n[exit {code}]  {printable}\n")
    finally:
        if log_handle is not None:
            log_handle.close()

    if check and code != 0:
        raise RuntimeError(f"command failed ({code}): {printable}")
    return code


def py(*args: str) -> list[str]:
    """Prefix a script invocation with the active Python interpreter."""
    return [sys.executable, *args]


def hf_env(hf_home: Path | str | None, *, offline: bool = True) -> dict[str, str]:
    """Build the Hugging Face cache/offline environment for a runner call."""
    env: dict[str, str] = {}
    if hf_home:
        env["HF_HOME"] = str(Path(hf_home).resolve())
    if offline:
        env["HF_DATASETS_OFFLINE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
    return env


# ---------------------------------------------------------------------------
# Embedding-cache hygiene
# ---------------------------------------------------------------------------

# Split names written by the current src/experiments/backbone.py.
_CANONICAL_CACHE_SPLITS = ("train-smoke", "test-smoke", "train-full", "test-full")


def resolve_embedding_cache_duplicates(
    *,
    project_root: Path | str = PROJECT_ROOT,
    apply: bool = False,
) -> pd.DataFrame:
    """Report (and optionally remove) stale duplicate embedding-cache entries.

    Runs 001/002 wrote smoke embeddings under ``*-limit-*-seed-*`` split
    directories; the current runner uses ``*-smoke`` / ``*-full``. Because the
    cache is content-addressed, the same digest can then exist under two split
    directories, which makes :meth:`EmbeddingCache.load` raise
    ``Expected one embedding cache ... found 2``. This keeps the canonical copy
    and drops the legacy duplicate (identical bytes).
    """
    cache_root = Path(project_root) / "outputs/research_runs/_embedding_cache"
    rows: list[dict[str, Any]] = []
    if not cache_root.exists():
        return pd.DataFrame()
    for dataset_dir in sorted(p for p in cache_root.iterdir() if p.is_dir()):
        by_digest: dict[str, list[Path]] = {}
        for npy in dataset_dir.glob("*/*.npy"):
            by_digest.setdefault(npy.stem, []).append(npy.parent)
        for digest, split_dirs in by_digest.items():
            if len(split_dirs) < 2:
                continue
            canonical = [d for d in split_dirs if d.name in _CANONICAL_CACHE_SPLITS]
            keep = (canonical or sorted(split_dirs, key=lambda d: d.name))[0]
            for split_dir in split_dirs:
                if split_dir == keep:
                    continue
                rows.append(
                    {
                        "dataset": dataset_dir.name,
                        "digest": digest[:12],
                        "kept": keep.name,
                        "removed": split_dir.name,
                        "applied": apply,
                    }
                )
                if apply:
                    for suffix in (".npy", ".json"):
                        (split_dir / f"{digest}{suffix}").unlink(missing_ok=True)
                    if not any(split_dir.iterdir()):
                        split_dir.rmdir()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Artifact discovery
# ---------------------------------------------------------------------------


def experiment_root(
    spec: ExperimentSpec, project_root: Path | str = PROJECT_ROOT
) -> Path:
    """Return ``outputs/research_runs/<experiment_id>`` for the active spec."""
    return Path(project_root) / spec.output_root / spec.experiment_id


def family_records(
    spec: ExperimentSpec,
    *,
    mode: str,
    project_root: Path | str = PROJECT_ROOT,
) -> tuple[RunRecord, ...]:
    """Discover completed runs for this spec digest and run mode only."""
    root = experiment_root(spec, project_root)
    if not root.exists():
        return ()
    return tuple(
        record
        for record in discover_runs(root)
        if record.mode == mode and record.spec_sha256 == spec.digest
    )


def primary_records(
    records: Iterable[RunRecord], *, canonical_hybrid_condition: str
) -> tuple[RunRecord, ...]:
    """Keep only the predeclared paper-facing final-method matrix."""
    return tuple(
        record
        for record in records
        if is_primary_record(
            record, canonical_hybrid_condition=canonical_hybrid_condition
        )
    )


def records_frame(records: Iterable[RunRecord]) -> pd.DataFrame:
    """Compact one-row-per-run view for quick inspection in the notebook."""
    rows = [
        {
            "dataset": r.dataset,
            "classifier": r.classifier,
            "seed": r.seed,
            "method": r.method,
            "condition": r.condition,
            "mode": r.mode,
            "final_accuracy": r.metrics.get("final_accuracy"),
            "coverage": r.metrics.get("coverage"),
            "mean_turns": r.metrics.get("mean_turns"),
            "source_sha256": (r.source_sha256 or "")[:12],
            "path": str(r.path),
        }
        for r in records
    ]
    return (
        pd.DataFrame(rows).sort_values(
            ["method", "dataset", "classifier", "seed", "condition"],
            ignore_index=True,
        )
        if rows
        else pd.DataFrame()
    )


def method_counts(records: Iterable[RunRecord]) -> pd.DataFrame:
    """Completed-condition counts per method, for gate accounting."""
    frame = records_frame(records)
    if frame.empty:
        return frame
    return frame.groupby("method").size().rename("completed").reset_index()


# ---------------------------------------------------------------------------
# Integrity checks (EXPERIMENT_PROCESS_AND_DECISIONS.md section 12)
# ---------------------------------------------------------------------------


class CheckResult:
    """Simple pass/fail record with a human-readable detail line."""

    def __init__(self, name: str, passed: bool, detail: str) -> None:
        self.name = name
        self.passed = passed
        self.detail = detail

    def __repr__(self) -> str:  # notebook-friendly
        mark = "PASS" if self.passed else "FAIL"
        return f"[{mark}] {self.name}: {self.detail}"


def check_spec_digest(
    records: Sequence[RunRecord], spec: ExperimentSpec
) -> CheckResult:
    bad = [r for r in records if r.spec_sha256 != spec.digest]
    return CheckResult(
        "spec digest in every manifest",
        not bad,
        "all runs match" if not bad else f"{len(bad)} runs on another digest",
    )


def check_single_source_hash(records: Sequence[RunRecord]) -> CheckResult:
    hashes = {r.source_sha256 for r in records if r.source_sha256}
    missing = [r for r in records if not r.source_sha256]
    ok = len(hashes) == 1 and not missing
    detail = f"source hashes={sorted(h[:12] for h in hashes)}"
    if missing:
        detail += f"; {len(missing)} runs without a source snapshot"
    return CheckResult("one executable source hash", ok, detail)


def check_k1_turn_cap(records: Sequence[RunRecord]) -> CheckResult:
    offenders: list[str] = []
    checked = 0
    for record in records:
        if record.method != "bgc_k1":
            continue
        predictions = pd.read_csv(record.path / "predictions.csv", usecols=["turns"])
        checked += 1
        if predictions["turns"].max() > 1:
            offenders.append(str(record.path))
    return CheckResult(
        "BGC K=1 max(turns) <= 1",
        not offenders,
        f"{checked} K=1 files checked" if not offenders else f"violations: {offenders}",
    )


def check_row_alignment(records: Sequence[RunRecord]) -> CheckResult:
    """Every predictions.csv has unique row_id; test size is stable per coordinate."""
    problems: list[str] = []
    sizes: dict[tuple[str, str, int], set[int]] = {}
    for record in records:
        frame = pd.read_csv(record.path / "predictions.csv", usecols=["row_id"])
        if frame["row_id"].duplicated().any():
            problems.append(f"duplicate row_id in {record.path}")
        key = (record.dataset, record.classifier, record.seed)
        sizes.setdefault(key, set()).add(len(frame))
    for key, observed in sizes.items():
        if len(observed) > 1:
            problems.append(f"{key}: inconsistent row counts {sorted(observed)}")
    return CheckResult(
        "unique, aligned row_id values",
        not problems,
        "ok" if not problems else "; ".join(problems),
    )


def check_condition_counts(
    records: Sequence[RunRecord],
    expected: dict[str, int],
) -> CheckResult:
    counts = method_counts(records)
    got = dict(zip(counts["method"], counts["completed"])) if not counts.empty else {}
    lines = [
        f"{method}: {got.get(method, 0)}/{want}"
        for method, want in sorted(expected.items())
    ]
    ok = all(got.get(method, 0) == want for method, want in expected.items())
    return CheckResult("condition counts", ok, "  ".join(lines))


def run_integrity_gate(
    records: Sequence[RunRecord],
    spec: ExperimentSpec,
    *,
    expected_counts: dict[str, int] | None = None,
) -> list[CheckResult]:
    results = [
        check_spec_digest(records, spec),
        check_single_source_hash(records),
        check_k1_turn_cap(records),
        check_row_alignment(records),
    ]
    if expected_counts:
        results.append(check_condition_counts(records, expected_counts))
    for result in results:
        print(result)
    return results


# ---------------------------------------------------------------------------
# Reporting / rendering
# ---------------------------------------------------------------------------


def load_report(report_dir: Path | str, name: str) -> pd.DataFrame:
    """Load one generated report CSV (run_inventory, benchmark_summary, ...)."""
    path = Path(report_dir) / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def benchmark_view(report_dir: Path | str) -> pd.DataFrame:
    """Headline columns from ``benchmark_summary.csv`` for the main table."""
    frame = load_report(report_dir, "benchmark_summary")
    preferred = [
        "dataset",
        "classifier",
        "method",
        "condition",
        "n_runs",
        "final_accuracy_mean",
        "final_accuracy_sd",
        "final_accuracy_ci_lower",
        "final_accuracy_ci_upper",
        "accuracy_returned_mean",
        "abstention_rate_mean",
        "set_coverage_mean",
        "average_set_size_mean",
        "singleton_rate_mean",
        "mean_turns_mean",
        "macro_f1_mean",
        "accuracy_coverage_auc_mean",
        "risk_coverage_auc_mean",
        "burden_coverage_auc_mean",
        "preliminary",
    ]
    columns = [c for c in preferred if c in frame.columns]
    return frame[columns]


def ablation_view(report_dir: Path | str) -> pd.DataFrame:
    """Paired-ablation table: bootstrap CI + exact McNemar + Holm p-values."""
    frame = load_report(report_dir, "paired_ablations")
    preferred = [
        "dataset",
        "classifier",
        "seed",
        "candidate_method",
        "candidate_condition",
        "reference_condition",
        "n_pairs",
        "accuracy_delta",
        "delta_ci_lower",
        "delta_ci_upper",
        "candidate_only_correct",
        "reference_only_correct",
        "mcnemar_p",
        "mcnemar_p_holm",
        "preliminary",
    ]
    columns = [c for c in preferred if c in frame.columns]
    return frame[columns]


def _aligned_correct(a: RunRecord, b: RunRecord) -> tuple[list[int], list[int]]:
    left = pd.read_csv(a.path / "predictions.csv", usecols=["row_id", "correct"])
    right = pd.read_csv(b.path / "predictions.csv", usecols=["row_id", "correct"])
    merged = left.merge(right, on="row_id", suffixes=("_a", "_b")).sort_values("row_id")
    if len(merged) != len(left) or len(merged) != len(right):
        raise ValueError(f"row_id sets differ: {a.path} vs {b.path}")
    return (
        merged["correct_a"].astype(int).tolist(),
        merged["correct_b"].astype(int).tolist(),
    )


def headline_paired_comparisons(
    records: Sequence[RunRecord],
    comparisons: Sequence[tuple[str, dict[str, str], dict[str, str]]],
    *,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
) -> pd.DataFrame:
    """Paired bootstrap + exact McNemar + Holm for explicit method pairs.

    Each entry in ``comparisons`` is ``(label, candidate_selector, reference_selector)``
    where a selector is a dict of RunRecord attribute -> value plus an optional
    ``condition_contains`` substring. Comparisons are made per aligned
    (dataset, classifier, seed) coordinate and Holm-corrected as one family.
    """

    def _select(selector: dict[str, str]) -> list[RunRecord]:
        contains = selector.get("condition_contains")
        picked = []
        for record in records:
            if any(
                key != "condition_contains" and getattr(record, key) != value
                for key, value in selector.items()
            ):
                continue
            if contains and contains not in record.condition:
                continue
            picked.append(record)
        return picked

    rows: list[dict[str, Any]] = []
    for label, cand_sel, ref_sel in comparisons:
        candidates = _select(cand_sel)
        references = _select(ref_sel)
        ref_index = {(r.dataset, r.classifier, r.seed): r for r in references}
        for candidate in candidates:
            reference = ref_index.get(
                (candidate.dataset, candidate.classifier, candidate.seed)
            )
            if reference is None:
                continue
            correct_a, correct_b = _aligned_correct(candidate, reference)
            boot = paired_bootstrap_difference(
                correct_a,
                correct_b,
                n_bootstrap=bootstrap_samples,
                confidence_level=confidence_level,
                seed=seed,
            )
            mcn = mcnemar_exact(correct_a, correct_b)
            rows.append(
                {
                    "comparison": label,
                    "dataset": candidate.dataset,
                    "classifier": candidate.classifier,
                    "seed": candidate.seed,
                    "n_pairs": len(correct_a),
                    "accuracy_delta": boot.difference,
                    "ci_lower": boot.lower,
                    "ci_upper": boot.upper,
                    "candidate_only_correct": mcn.a_only_correct,
                    "reference_only_correct": mcn.b_only_correct,
                    "mcnemar_p": mcn.p_value,
                }
            )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["mcnemar_p_holm"] = list(holm_bonferroni(frame["mcnemar_p"]))
    return frame


# ---------------------------------------------------------------------------
# Diagnostics and explainability
# ---------------------------------------------------------------------------


def acb_scatter(benchmark_view_frame: pd.DataFrame, title: str, out_path: Path | str):
    """Accuracy-vs-coverage operating-point scatter (marker size = burden)."""
    import matplotlib.pyplot as plt

    frame = benchmark_view_frame.copy()
    for column in ("final_accuracy_mean", "accuracy_returned_mean", "mean_turns_mean"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    coverage_col = (
        "accuracy_returned_mean" if "accuracy_returned_mean" in frame.columns else None
    )
    frame = frame.dropna(subset=["final_accuracy_mean", "mean_turns_mean"])
    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = 60 + frame["mean_turns_mean"].clip(lower=0) * 220
    xs = frame[coverage_col] if coverage_col else frame["final_accuracy_mean"]
    ax.scatter(xs, frame["final_accuracy_mean"], s=sizes, alpha=0.75)
    for _, row in frame.iterrows():
        ax.annotate(
            f"{row['method']}",
            (xs.loc[row.name], row["final_accuracy_mean"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )
    ax.set_xlabel(
        "accuracy on returned predictions" if coverage_col else "final accuracy"
    )
    ax.set_ylabel("final accuracy (unresolved = wrong)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def _maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value


def belief_trace(predictions_csv: Path | str, row_id: int) -> dict[str, Any]:
    """Read one canonical DS-engine trace from a completed ``bgc_k*`` run.

    Nothing is re-run. The resolver records telemetry around decisions made
    through ``DSMassFunction``; this helper only renders those saved fields.
    """
    frame = pd.read_csv(predictions_csv)
    match = frame.loc[frame["row_id"] == row_id]
    if match.empty:
        raise KeyError(f"row_id {row_id} not in {predictions_csv}")
    record = match.iloc[0].to_dict()
    option_sets = _maybe_json(record.get("option_sets"))
    responses = _maybe_json(record.get("responses"))
    conflicts = _maybe_json(record.get("conflicts"))
    scopes = _maybe_json(record.get("scopes"))
    beliefs = _maybe_json(record.get("belief_trace"))
    turns = []
    for index, options in enumerate(option_sets or []):
        turns.append(
            {
                "turn": index + 1,
                "options": options,
                "response": (responses or [None] * (index + 1))[index],
                "conflict": (conflicts or [None] * (index + 1))[index],
                "scope": (scopes or [None] * (index + 1))[index],
            }
        )
    trace = {
        "row_id": row_id,
        "query": record.get("query"),
        "true_intent": record.get("true_intent"),
        "predicted_intent": record.get("predicted_intent"),
        "status": record.get("status"),
        "confidence": record.get("confidence"),
        "belief_trace": beliefs,
        "turns": turns,
    }
    print(f"query           : {trace['query']}")
    print(f"true intent     : {trace['true_intent']}")
    for turn in turns:
        print(
            f"  turn {turn['turn']}: scope={turn['scope']} options={turn['options']} "
            f"-> response={turn['response']!r} (conflict={turn['conflict']})"
        )
    print(f"committed intent: {trace['predicted_intent']}  ({trace['status']})")
    print(f"belief states   : {len(beliefs or [])}")
    return trace
