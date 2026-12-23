"""Build reproducible benchmark and paired-ablation tables from run artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t

from config.hierarchy_loader import load_hierarchy_from_json
from src.utils.evaluation_curves import AccuracyCoverageBurdenAnalyzer
from src.utils.faithfulness import FaithfulnessValidator

from .artifacts import executable_source_digest_from_manifest
from .explanation_metrics import (
    BRANCH_OUTCOME_METRICS,
    RESPONSE_EXPLANATION_METRICS,
    branch_outcome_metrics,
    response_anchored_metrics,
)
from .statistics import (
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_difference,
)

FAITHFULNESS_METRICS = (
    "faithfulness_rate",
    "commitment_belief_consistency_pass_rate",
    "uncertainty_reduction_pass_rate",
    "gold_belief_monotonicity_pass_rate",
    "faithfulness_validated_n",
)

SELECTIVE_METRICS = (
    "risk_coverage_auc",
    "accuracy_coverage_auc",
    "burden_coverage_auc",
)

SELECTIVE_CURVE_COLUMNS = (
    "threshold",
    "accuracy",
    "coverage",
    "num_accepted",
    "avg_confidence",
    "avg_burden",
    "total_burden",
    "max_burden",
    "dataset",
    "classifier",
    "seed",
    "method",
    "condition",
    "mode",
    "source_sha256",
)

SUMMARY_METRICS = (
    (
        "final_accuracy",
        "macro_f1",
        "accuracy_returned",
        "abstention_rate",
        "coverage",
        "set_coverage",
        "average_set_size",
        "singleton_rate",
        "mean_turns",
        "clarification_rate",
        "mean_latency_ms",
        "total_conflict_rate",
        "llm_calls",
        "response_cache_hits",
        "input_tokens",
        "output_tokens",
    )
    + FAITHFULNESS_METRICS
    + SELECTIVE_METRICS
    + RESPONSE_EXPLANATION_METRICS
    + BRANCH_OUTCOME_METRICS
)


@dataclass(frozen=True)
class RunRecord:
    """One complete, self-describing experimental condition."""

    path: Path
    dataset: str
    classifier: str
    seed: int
    method: str
    condition: str
    mode: str
    git_dirty: bool
    spec_sha256: str
    source_sha256: str | None
    metrics: dict[str, Any]

    @property
    def preliminary(self) -> bool:
        """Whether the run must not be presented as a final research result."""
        return self.mode in {"smoke", "pilot"} or self.source_sha256 is None


def discover_runs(experiment_root: str | Path) -> tuple[RunRecord, ...]:
    """Discover only runs whose summaries explicitly say they completed."""
    root = Path(experiment_root)
    records: list[RunRecord] = []
    for summary_path in sorted(root.glob("**/run_summary.json")):
        run_dir = summary_path.parent
        manifest_path = run_dir / "manifest.json"
        metrics_path = run_dir / "metrics.json"
        if not manifest_path.is_file() or not metrics_path.is_file():
            continue
        summary = _read_json(summary_path)
        if summary.get("status") != "complete":
            continue
        manifest = _read_json(manifest_path)
        identity = manifest["identity"]
        condition = str(identity["condition"])
        if condition == "smoke" or condition.endswith("--smoke"):
            mode = "smoke"
        elif condition.endswith("--pilot"):
            mode = "pilot"
        else:
            mode = "full"
        records.append(
            RunRecord(
                path=run_dir,
                dataset=str(identity["dataset"]),
                classifier=str(identity["classifier"]),
                seed=int(identity["seed"]),
                method=str(identity["method"]),
                condition=condition,
                mode=mode,
                git_dirty=bool(manifest.get("git_dirty", True)),
                spec_sha256=str(manifest["spec_sha256"]),
                source_sha256=executable_source_digest_from_manifest(
                    root.parent, manifest
                ),
                metrics=_read_json(metrics_path),
            )
        )
    return tuple(records)


def inventory_frame(records: Iterable[RunRecord]) -> pd.DataFrame:
    """Flatten run identity, provenance, and scalar metrics."""
    rows: list[dict[str, Any]] = []
    for record in records:
        row = {
            "dataset": record.dataset,
            "classifier": record.classifier,
            "seed": record.seed,
            "method": record.method,
            "condition": record.condition,
            "mode": record.mode,
            "preliminary": record.preliminary,
            "git_dirty": record.git_dirty,
            "spec_sha256": record.spec_sha256,
            "source_sha256": record.source_sha256,
            "artifact_path": str(record.path),
        }
        row.update({metric: record.metrics.get(metric) for metric in SUMMARY_METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def benchmark_summary(records: Iterable[RunRecord]) -> pd.DataFrame:
    """Aggregate repeated seeds with t intervals rather than pooling examples."""
    inventory = inventory_frame(records)
    if inventory.empty:
        return inventory
    keys = [
        "dataset",
        "classifier",
        "method",
        "condition",
        "mode",
        "source_sha256",
    ]
    rows: list[dict[str, Any]] = []
    for coordinates, group in inventory.groupby(keys, dropna=False, sort=True):
        row = dict(zip(keys, coordinates))
        row["n_runs"] = len(group)
        row["seeds"] = ",".join(str(value) for value in sorted(group["seed"]))
        row["preliminary"] = bool(group["preliminary"].any())
        for metric in SUMMARY_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if not len(values):
                continue
            mean, standard_deviation, lower, upper = mean_t_interval(values)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = standard_deviation
            row[f"{metric}_ci_lower"] = lower
            row[f"{metric}_ci_upper"] = upper
        rows.append(row)
    return pd.DataFrame(rows)


def mean_t_interval(
    values: Iterable[float],
    *,
    confidence_level: float = 0.95,
) -> tuple[float, float, float, float]:
    """Return mean, sample SD, and a two-sided t confidence interval."""
    array = np.asarray(tuple(values), dtype=float)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("values must be a non-empty finite sequence")
    mean = float(array.mean())
    if len(array) == 1:
        return mean, 0.0, mean, mean
    standard_deviation = float(array.std(ddof=1))
    standard_error = standard_deviation / np.sqrt(len(array))
    critical = float(t.ppf((1.0 + confidence_level) / 2.0, len(array) - 1))
    margin = critical * standard_error
    return mean, standard_deviation, mean - margin, mean + margin


def is_primary_record(record: RunRecord, *, canonical_hybrid_condition: str) -> bool:
    """Return whether an artifact belongs to the paper-facing primary matrix.

    Mechanism variants remain preserved in the experiment tree, but they are
    exploratory unless their complete, predeclared matrix is explicitly used
    in a separate analysis. This predicate keeps final reporting and integrity
    gates limited to one canonical BGC configuration per interaction budget.
    """
    condition = record.condition
    if record.method == "b1":
        return condition == "full"
    if record.method == "b2":
        return condition.startswith("coverage-") and condition.endswith("--full")
    if record.method == "b3":
        return condition.startswith("top-") and condition.endswith("--full")
    if record.method == "b4":
        return condition.startswith("alpha-") and condition.endswith("--full")
    if record.method == "b4_selected":
        return condition.startswith("selected-alpha-") and condition.endswith("--full")
    if record.method == "b5":
        return condition.startswith("direct-single-") and condition.endswith("--full")
    if record.method == "b5_top3":
        return condition.startswith("direct-top3-") and condition.endswith("--full")
    if record.method in {"b5_clarification_k1", "b5_clarification_k5"}:
        return condition.startswith("controller-") and condition.endswith("--full")
    if record.method in {"bgc_k1", "bgc_k5"}:
        return condition.startswith(canonical_hybrid_condition + "--")
    return False


def paired_ablation_frame(
    records: Iterable[RunRecord],
    *,
    reference_method: str,
    reference_condition_contains: str,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
) -> pd.DataFrame:
    """Compare aligned prediction rows against one canonical reference per seed."""
    available = tuple(records)
    references = tuple(
        record
        for record in available
        if record.method == reference_method
        and reference_condition_contains in record.condition
    )
    comparisons: list[dict[str, Any]] = []
    for reference in references:
        family = tuple(
            record
            for record in available
            if record.dataset == reference.dataset
            and record.classifier == reference.classifier
            and record.seed == reference.seed
            and record.mode == reference.mode
            and record.source_sha256 == reference.source_sha256
            and record.path != reference.path
        )
        family_rows: list[dict[str, Any]] = []
        for candidate in family:
            candidate_correct, reference_correct = _aligned_correctness(
                candidate,
                reference,
            )
            bootstrap = paired_bootstrap_difference(
                candidate_correct,
                reference_correct,
                n_bootstrap=bootstrap_samples,
                confidence_level=confidence_level,
                seed=seed,
            )
            mcnemar = mcnemar_exact(candidate_correct, reference_correct)
            family_rows.append(
                {
                    "dataset": candidate.dataset,
                    "classifier": candidate.classifier,
                    "seed": candidate.seed,
                    "mode": candidate.mode,
                    "candidate_method": candidate.method,
                    "candidate_condition": candidate.condition,
                    "reference_method": reference.method,
                    "reference_condition": reference.condition,
                    "n_pairs": len(candidate_correct),
                    "accuracy_delta": bootstrap.difference,
                    "delta_ci_lower": bootstrap.lower,
                    "delta_ci_upper": bootstrap.upper,
                    "candidate_only_correct": mcnemar.a_only_correct,
                    "reference_only_correct": mcnemar.b_only_correct,
                    "discordant": mcnemar.discordant,
                    "mcnemar_p": mcnemar.p_value,
                    "preliminary": candidate.preliminary or reference.preliminary,
                }
            )
        if family_rows:
            adjusted = holm_bonferroni(row["mcnemar_p"] for row in family_rows)
            for row, p_value in zip(family_rows, adjusted):
                row["mcnemar_p_holm"] = p_value
            comparisons.extend(family_rows)
    return pd.DataFrame(comparisons)


def outcome_frame(records: Iterable[RunRecord]) -> pd.DataFrame:
    """Recompute decision metrics from saved predictions for each run.

    This is intentionally separate from :func:`benchmark_summary`: the latter
    aggregates scalar metrics across repeated runs, while this function keeps
    each dataset/classifier/seed decision file visible.  ``FinalAcc`` uses all
    scored rows.  ``AccPred`` uses only rows with a returned final intent.
    """
    rows: list[dict[str, Any]] = []
    for record in records:
        decisions = _aligned_decisions(record)
        candidate_metrics = _candidate_set_metrics(record)
        returned = decisions["returned"].to_numpy(dtype=bool)
        correct = decisions["correct"].to_numpy(dtype=bool)
        n = len(decisions)
        returned_n = int(returned.sum())
        row: dict[str, Any] = {
            "dataset": record.dataset,
            "classifier": record.classifier,
            "seed": record.seed,
            "method": record.method,
            "condition": record.condition,
            "mode": record.mode,
            "source_sha256": record.source_sha256,
            "preliminary": record.preliminary,
            "n": n,
            "returned_n": returned_n,
            "abstained_n": int(n - returned_n),
            "final_accuracy": float(correct.mean()),
            "accuracy_returned": (
                float(correct[returned].mean()) if returned_n else np.nan
            ),
            "coverage": float(returned.mean()),
            "abstention_rate": float((~returned).mean()),
            **candidate_metrics,
            "mean_turns": record.metrics.get("mean_turns", 0.0),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def paired_returned_prediction_frame(
    records: Iterable[RunRecord],
    *,
    reference_method: str,
    reference_condition_contains: str,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
) -> pd.DataFrame:
    """Compare correctness only where both methods returned a final intent.

    The result is a conditional, matched-return analysis rather than the
    primary full-test-split comparison.  It therefore reports the common
    denominator and each arm's exclusions explicitly.  Deltas are candidate
    minus reference, as in :func:`paired_ablation_frame`.
    """
    available = tuple(records)
    references = tuple(
        record
        for record in available
        if record.method == reference_method
        and reference_condition_contains in record.condition
    )
    comparisons: list[dict[str, Any]] = []
    for reference in references:
        family = tuple(
            record
            for record in available
            if record.dataset == reference.dataset
            and record.classifier == reference.classifier
            and record.seed == reference.seed
            and record.mode == reference.mode
            and record.source_sha256 == reference.source_sha256
            and record.path != reference.path
        )
        family_rows: list[dict[str, Any]] = []
        reference_decisions = _aligned_decisions(reference).rename(
            columns={"correct": "correct_reference", "returned": "returned_reference"}
        )
        for candidate in family:
            candidate_decisions = _aligned_decisions(candidate).rename(
                columns={
                    "correct": "correct_candidate",
                    "returned": "returned_candidate",
                }
            )
            paired = candidate_decisions.merge(reference_decisions, on="row_id")
            if len(paired) != len(candidate_decisions) or len(paired) != len(
                reference_decisions
            ):
                raise ValueError(
                    "Paired comparisons require identical row_id sets: "
                    f"{candidate.path} versus {reference.path}"
                )
            common = paired["returned_candidate"] & paired["returned_reference"]
            n_common = int(common.sum())
            if not n_common:
                raise ValueError(
                    "Matched-return comparison has no shared committed rows: "
                    f"{candidate.path} versus {reference.path}"
                )
            candidate_correct = paired.loc[common, "correct_candidate"].to_numpy(
                dtype=bool
            )
            reference_correct = paired.loc[common, "correct_reference"].to_numpy(
                dtype=bool
            )
            bootstrap = paired_bootstrap_difference(
                candidate_correct,
                reference_correct,
                n_bootstrap=bootstrap_samples,
                confidence_level=confidence_level,
                seed=seed,
            )
            mcnemar = mcnemar_exact(candidate_correct, reference_correct)
            family_rows.append(
                {
                    "dataset": candidate.dataset,
                    "classifier": candidate.classifier,
                    "seed": candidate.seed,
                    "mode": candidate.mode,
                    "candidate_method": candidate.method,
                    "candidate_condition": candidate.condition,
                    "reference_method": reference.method,
                    "reference_condition": reference.condition,
                    "n_full_pairs": len(paired),
                    "n_both_returned": n_common,
                    "candidate_only_returned_n": int(
                        (
                            paired["returned_candidate"] & ~paired["returned_reference"]
                        ).sum()
                    ),
                    "reference_only_returned_n": int(
                        (
                            ~paired["returned_candidate"] & paired["returned_reference"]
                        ).sum()
                    ),
                    "candidate_accuracy_on_common_returned": float(
                        candidate_correct.mean()
                    ),
                    "reference_accuracy_on_common_returned": float(
                        reference_correct.mean()
                    ),
                    "accuracy_delta_common_returned": bootstrap.difference,
                    "delta_ci_lower": bootstrap.lower,
                    "delta_ci_upper": bootstrap.upper,
                    "candidate_only_correct": mcnemar.a_only_correct,
                    "reference_only_correct": mcnemar.b_only_correct,
                    "discordant": mcnemar.discordant,
                    "mcnemar_p": mcnemar.p_value,
                    "preliminary": candidate.preliminary or reference.preliminary,
                }
            )
        if family_rows:
            adjusted = holm_bonferroni(row["mcnemar_p"] for row in family_rows)
            for row, p_value in zip(family_rows, adjusted):
                row["mcnemar_p_holm"] = p_value
            comparisons.extend(family_rows)
    return pd.DataFrame(comparisons)


def interaction_decomposition(records: Iterable[RunRecord]) -> pd.DataFrame:
    """Report final accuracy separately for rows with and without clarification."""
    rows: list[dict[str, Any]] = []
    for record in records:
        predictions_path = record.path / "predictions.csv"
        header = pd.read_csv(predictions_path, nrows=0).columns
        if "turns" not in header or "correct" not in header:
            continue
        frame = pd.read_csv(predictions_path, usecols=["turns", "correct"])
        turns = pd.to_numeric(frame["turns"], errors="raise")
        correct = frame["correct"].astype(bool)
        clarified = turns > 0
        row: dict[str, Any] = {
            "dataset": record.dataset,
            "classifier": record.classifier,
            "seed": record.seed,
            "method": record.method,
            "condition": record.condition,
            "mode": record.mode,
            "source_sha256": record.source_sha256,
            "preliminary": record.preliminary,
            "n": len(frame),
            "no_cq_n": int((~clarified).sum()),
            "cq_n": int(clarified.sum()),
            "cq_rate": float(clarified.mean()),
        }
        row["no_cq_accuracy"] = (
            float(correct[~clarified].mean()) if (~clarified).any() else np.nan
        )
        row["cq_accuracy"] = (
            float(correct[clarified].mean()) if clarified.any() else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _faithfulness_metrics(record: RunRecord) -> dict[str, float | int | None]:
    """Validate saved hybrid traces without rerunning inference.

    Faithfulness is only applicable to BGC rows with an inline ``belief_trace``.
    Missing traces are reported as not applicable, never as a zero score.
    """
    keys = FAITHFULNESS_METRICS
    if not record.method.startswith("bgc_"):
        return {key: None for key in keys}
    predictions_path = record.path / "predictions.csv"
    if not predictions_path.is_file():
        return {key: None for key in keys}
    frame = pd.read_csv(predictions_path)
    if "belief_trace" not in frame.columns:
        return {key: None for key in keys}

    hierarchy_path = (
        Path(__file__).resolve().parents[2]
        / "config"
        / "hierarchies"
        / f"{record.dataset}_hierarchy.json"
    )
    valid_intents = None
    if hierarchy_path.is_file():
        hierarchy = load_hierarchy_from_json(hierarchy_path)
        valid_intents = tuple(
            node for node, children in hierarchy.items() if not children
        )
    validator = FaithfulnessValidator(valid_intents=valid_intents)
    per_row: list[dict[str, bool]] = []
    for index, row in frame.iterrows():
        raw_trace = row["belief_trace"]
        try:
            trace = json.loads(raw_trace) if isinstance(raw_trace, str) else raw_trace
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Malformed belief_trace in {predictions_path}, row {index}"
            ) from error
        if not isinstance(trace, list) or not trace:
            raise ValueError(f"Empty belief_trace in {predictions_path}, row {index}")
        history: list[tuple[dict[str, float], str]] = []
        for trace_index, entry in enumerate(trace):
            if not isinstance(entry, dict) or not isinstance(entry.get("belief"), dict):
                raise TypeError(
                    f"Malformed belief_trace entry in {predictions_path}, "
                    f"row {index}, entry {trace_index}"
                )
            history.append(
                (
                    {
                        str(label): float(value)
                        for label, value in entry["belief"].items()
                    },
                    str(entry.get("turn", trace_index)),
                )
            )

        prediction = row.get("predicted_intent")
        if pd.isna(prediction):
            prediction = None
        commitment = validator.test_commitment_belief_consistency(
            prediction=str(prediction) if prediction is not None else None,
            confidence=row.get("confidence"),
            final_belief=history[-1][0],
            query_id=str(row.get("row_id", index)),
        )
        monotonicity = validator.test_belief_monotonicity(
            history,
            str(row.get("true_intent", "")),
            query_id=str(row.get("row_id", index)),
        )
        uncertainty = validator.test_uncertainty_reduction(
            history,
            query_id=str(row.get("row_id", index)),
        )
        per_row.append(
            {
                "commitment_belief_consistency": bool(commitment["passed"]),
                "uncertainty_reduction": bool(uncertainty["passed"]),
                "gold_belief_monotonicity": bool(monotonicity["passed"]),
            }
        )

    validated = len(per_row)
    if not validated:
        return {key: None for key in keys}
    return {
        "faithfulness_rate": float(
            np.mean(
                [
                    result["commitment_belief_consistency"]
                    and result["uncertainty_reduction"]
                    for result in per_row
                ]
            )
        ),
        "commitment_belief_consistency_pass_rate": float(
            np.mean([result["commitment_belief_consistency"] for result in per_row])
        ),
        "uncertainty_reduction_pass_rate": float(
            np.mean([result["uncertainty_reduction"] for result in per_row])
        ),
        "gold_belief_monotonicity_pass_rate": float(
            np.mean([result["gold_belief_monotonicity"] for result in per_row])
        ),
        "faithfulness_validated_n": validated,
    }


def _selective_analysis(
    record: RunRecord,
) -> tuple[dict[str, float | None], pd.DataFrame | None]:
    """Derive risk--coverage and burden curves from saved predictions.

    This is deliberately report-time analysis.  It never changes a run's
    commitment decisions or rewrites its metrics artifact.  A confidence
    column is required for a meaningful selective curve; baselines without
    one are reported as not applicable rather than as zero.
    """
    not_applicable = {key: None for key in SELECTIVE_METRICS}
    predictions_path = record.path / "predictions.csv"
    if not predictions_path.is_file():
        return not_applicable, None

    header = pd.read_csv(predictions_path, nrows=0).columns
    required = {"predicted_intent", "true_intent", "confidence"}
    if not required.issubset(header):
        return not_applicable, None

    columns = [*sorted(required)]
    has_turns = "turns" in header
    if has_turns:
        columns.append("turns")
    frame = pd.read_csv(predictions_path, usecols=columns)
    if frame.empty:
        return not_applicable, None

    confidence = pd.to_numeric(frame["confidence"], errors="coerce")
    if confidence.isna().any() or not np.isfinite(confidence.to_numpy()).all():
        raise ValueError(f"Non-finite confidence in {predictions_path}")
    interactions: list[int] | None = None
    if has_turns:
        turns = pd.to_numeric(frame["turns"], errors="coerce")
        if turns.isna().any() or not np.isfinite(turns.to_numpy()).all():
            raise ValueError(f"Non-finite turns in {predictions_path}")
        interactions = [int(value) for value in turns]

    predictions = [
        None if pd.isna(value) else str(value) for value in frame["predicted_intent"]
    ]
    true_labels = [str(value) for value in frame["true_intent"]]
    analyzer = AccuracyCoverageBurdenAnalyzer()
    curves = analyzer.generate_acc_curves(
        predictions,
        true_labels,
        [float(value) for value in confidence],
        interactions=interactions,
    )
    coverage = curves["coverage"].to_numpy(dtype=float)
    accuracy = curves["accuracy"].to_numpy(dtype=float)
    order = np.argsort(coverage, kind="stable")
    risk_auc = float(np.trapezoid(1.0 - accuracy[order], coverage[order]))
    accuracy_auc = float(np.trapezoid(accuracy[order], coverage[order]))
    burden_auc: float | None = None
    if "avg_burden" in curves.columns:
        burden = curves["avg_burden"].to_numpy(dtype=float)
        burden_auc = float(np.trapezoid(burden[order], coverage[order]))

    metrics = {
        "risk_coverage_auc": risk_auc,
        "accuracy_coverage_auc": accuracy_auc,
        "burden_coverage_auc": burden_auc,
    }
    curve = curves.assign(
        dataset=record.dataset,
        classifier=record.classifier,
        seed=record.seed,
        method=record.method,
        condition=record.condition,
        mode=record.mode,
        source_sha256=record.source_sha256,
    )
    return metrics, curve


def _response_explanation_metrics(record: RunRecord) -> dict[str, float | None]:
    """Derive response-anchored explanation metrics from a hybrid trace."""
    not_applicable = {key: None for key in RESPONSE_EXPLANATION_METRICS}
    if not record.method.startswith("bgc_"):
        return not_applicable
    predictions_path = record.path / "predictions.csv"
    if not predictions_path.is_file():
        return not_applicable
    frame = pd.read_csv(predictions_path)
    hierarchy_path = (
        Path(__file__).resolve().parents[2]
        / "config"
        / "hierarchies"
        / f"{record.dataset}_hierarchy.json"
    )
    label_count = None
    if hierarchy_path.is_file():
        hierarchy = load_hierarchy_from_json(hierarchy_path)
        label_count = sum(not children for children in hierarchy.values())
    return response_anchored_metrics(frame, label_count=label_count)


def _branch_outcome_metrics(record: RunRecord) -> dict[str, float | int | None]:
    """Derive gold-anchored per-branch belief movement from a hybrid trace."""
    not_applicable: dict[str, float | int | None] = {
        key: None for key in BRANCH_OUTCOME_METRICS
    }
    if not record.method.startswith("bgc_"):
        return not_applicable
    predictions_path = record.path / "predictions.csv"
    if not predictions_path.is_file():
        return not_applicable
    return branch_outcome_metrics(pd.read_csv(predictions_path))


def write_report_tables(
    records: Iterable[RunRecord],
    output_dir: str | Path,
    *,
    reference_method: str,
    reference_condition_contains: str,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, Path]:
    """Write machine-readable CSV plus publication-oriented Markdown/LaTeX."""
    enriched_records: list[RunRecord] = []
    selective_curves: list[pd.DataFrame] = []
    for record in records:
        selective_metrics, curve = _selective_analysis(record)
        if curve is not None:
            selective_curves.append(curve)
        enriched_records.append(
            replace(
                record,
                metrics={
                    **record.metrics,
                    **_faithfulness_metrics(record),
                    **selective_metrics,
                    **_response_explanation_metrics(record),
                    **_branch_outcome_metrics(record),
                },
            )
        )
    records = tuple(enriched_records)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    inventory = inventory_frame(records)
    summary = benchmark_summary(records)
    ablations = paired_ablation_frame(
        records,
        reference_method=reference_method,
        reference_condition_contains=reference_condition_contains,
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
        seed=seed,
    )
    decomposition = interaction_decomposition(records)
    paths = {
        "inventory": destination / "run_inventory.csv",
        "summary": destination / "benchmark_summary.csv",
        "ablations": destination / "paired_ablations.csv",
        "interaction_decomposition": destination / "interaction_decomposition.csv",
        "selective_curves": destination / "accuracy_coverage_burden_curves.csv",
        "markdown": destination / "benchmark_summary.md",
        "latex": destination / "benchmark_summary.tex",
    }
    inventory.to_csv(paths["inventory"], index=False)
    summary.to_csv(paths["summary"], index=False)
    ablations.to_csv(paths["ablations"], index=False)
    decomposition.to_csv(paths["interaction_decomposition"], index=False)
    curves = (
        pd.concat(selective_curves, ignore_index=True)
        if selective_curves
        else pd.DataFrame(columns=SELECTIVE_CURVE_COLUMNS)
    )
    curves.to_csv(paths["selective_curves"], index=False)
    paths["markdown"].write_text(_markdown_table(summary), encoding="utf-8")
    latex_warning = (
        "% PRELIMINARY: includes smoke runs or runs without source snapshots.\n"
        if not summary.empty and summary["preliminary"].any()
        else "% Complete versioned full-run artifacts.\n"
    )
    paths["latex"].write_text(
        latex_warning + summary.to_latex(index=False),
        encoding="utf-8",
    )
    return paths


def _aligned_correctness(
    candidate: RunRecord,
    reference: RunRecord,
) -> tuple[np.ndarray, np.ndarray]:
    left = _correctness_rows(candidate)
    right = _correctness_rows(reference)
    if left["row_id"].duplicated().any() or right["row_id"].duplicated().any():
        raise ValueError("Paired comparisons require unique row_id values")
    left_ids = set(left["row_id"])
    right_ids = set(right["row_id"])
    if left_ids != right_ids:
        raise ValueError(
            "Paired comparison row_id sets differ: "
            f"{candidate.path} versus {reference.path}"
        )
    paired = left.merge(right, on="row_id", suffixes=("_candidate", "_reference"))
    paired = paired.sort_values("row_id")
    return (
        paired["correct_candidate"].astype(bool).to_numpy(),
        paired["correct_reference"].astype(bool).to_numpy(),
    )


def _correctness_rows(record: RunRecord) -> pd.DataFrame:
    """Read row identifiers and full-split correctness from one prediction file."""
    path = record.path / "predictions.csv"
    rows = pd.read_csv(path, usecols=["row_id", "correct"])
    if rows.empty:
        raise ValueError(f"{path} has no prediction rows")
    if rows["row_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate row_id values")
    if rows["correct"].isna().any():
        raise ValueError(f"{path} contains missing correctness values")
    return rows


def _aligned_decisions(record: RunRecord) -> pd.DataFrame:
    """Read the final decision fields required for aligned analyses."""
    path = record.path / "predictions.csv"
    header = pd.read_csv(path, nrows=0).columns
    required = {"row_id", "correct", "predicted_intent"}
    missing = required.difference(header)
    if missing:
        raise ValueError(
            f"{path} is missing required prediction fields: {sorted(missing)}"
        )
    decisions = pd.read_csv(path, usecols=sorted(required))
    if decisions.empty:
        raise ValueError(f"{path} has no prediction rows")
    if decisions["row_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate row_id values")
    if decisions["correct"].isna().any():
        raise ValueError(f"{path} contains missing correctness values")
    prediction = decisions["predicted_intent"]
    decisions["returned"] = prediction.notna() & prediction.astype(str).str.strip().ne(
        ""
    )
    decisions["correct"] = decisions["correct"].astype(bool)
    return decisions[["row_id", "correct", "returned"]]


def _candidate_set_metrics(record: RunRecord) -> dict[str, float]:
    """Compute the CICC candidate-set measures from one saved prediction file.

    Set-producing methods persist their original candidate set in
    ``candidate_set``.  Final-decision methods instead use a singleton set for
    a returned intent and an empty set for abstention.  This preserves the
    distinction between candidate coverage and final committed accuracy.
    ``average_set_size`` is ``E[|C| | |C| > 0]``.
    """
    path = record.path / "predictions.csv"
    header = pd.read_csv(path, nrows=0).columns
    required = {"true_intent", "predicted_intent"}
    missing = required.difference(header)
    if missing:
        raise ValueError(f"{path} is missing candidate-set fields: {sorted(missing)}")
    columns = sorted(
        required | ({"candidate_set"} if "candidate_set" in header else set())
    )
    frame = pd.read_csv(path, usecols=columns)
    if frame.empty:
        raise ValueError(f"{path} has no prediction rows")

    if "candidate_set" in frame:
        sets = [_parse_candidate_set(value, path) for value in frame["candidate_set"]]
    else:
        sets = [
            () if pd.isna(value) or not str(value).strip() else (str(value),)
            for value in frame["predicted_intent"]
        ]
    sizes = np.asarray([len(values) for values in sets], dtype=int)
    non_empty = sizes > 0
    truth = frame["true_intent"].astype(str).to_numpy(dtype=object)
    covered = np.asarray(
        [label in candidates for label, candidates in zip(truth, sets)], dtype=bool
    )
    return {
        "set_coverage": float(covered.mean()),
        "average_set_size": float(sizes[non_empty].mean())
        if non_empty.any()
        else np.nan,
        "singleton_rate": float((sizes == 1).mean()),
    }


def _parse_candidate_set(value: Any, path: Path) -> tuple[str, ...]:
    """Parse one persisted candidate-set cell without silently changing it."""
    if pd.isna(value):
        return ()
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as error:
        raise ValueError(f"Malformed candidate_set in {path}: {value!r}") from error
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise TypeError(f"candidate_set must be a JSON list of labels in {path}")
    return tuple(parsed)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "<!-- No complete runs matched this report. -->\n"
    preferred = [
        "dataset",
        "classifier",
        "method",
        "condition",
        "source_sha256",
        "n_runs",
        "final_accuracy_mean",
        "final_accuracy_sd",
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
        "belief_response_alignment_mean",
        "evidence_informativeness_mean",
        "choice_turn_rate_mean",
        "open_rephrase_turn_rate_mean",
        "scope_responsiveness_mean",
        "rephrase_gold_belief_gain_rate_mean",
        "rephrase_turn_n_mean",
        "choice_gold_belief_gain_rate_mean",
        "choice_turn_n_mean",
        "preliminary",
    ]
    columns = [column for column in preferred if column in frame.columns]
    if frame["source_sha256"].nunique(dropna=False) <= 1:
        columns.remove("source_sha256")
    rendered = frame[columns].copy()
    if "source_sha256" in rendered:
        rendered["source_sha256"] = rendered["source_sha256"].map(
            lambda value: str(value)[:12]
        )
    for column in rendered.select_dtypes(include=["float"]).columns:
        rendered[column] = rendered[column].map(lambda value: f"{value:.4f}")
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rendered.itertuples(index=False, name=None)
    ]
    warning = (
        "<!-- PRELIMINARY: includes smoke runs or runs without source snapshots; "
        "not paper results. -->"
        if frame["preliminary"].any()
        else "<!-- Complete versioned full-run artifacts. -->"
    )
    return "\n".join((warning, "", header, separator, *rows, ""))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
