#!/usr/bin/env python3
"""Isolate the scientific effect of the optional Case 2 decision branch.

This is an analysis-only command: it reads completed artifacts, runs no model,
makes no API call, and does not mutate the DS engine. It pairs the canonical
``hierarchy--hcd--leaf_only`` BGC condition with the otherwise-identical
``hierarchy--hcd--all_nodes`` ablation.

The primary, pre-treatment slice contains rows whose *initial* decision state
has no confident leaf but does have a confident eligible parent. A second
trajectory diagnostic checks whether Case 2 could become eligible after a
canonical clarification reply. Only rows that are never eligible on that
canonical trajectory are expected to remain identical between conditions.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.reporting import mean_t_interval
from src.experiments.statistics import holm_bonferroni, mcnemar_exact
from src.models.ds_mass_function import DSMassFunction

DEFAULT_LEAF = 0.3
DEFAULT_INTERNAL = 0.5


def eligible_parents(engine: DSMassFunction) -> tuple[str, ...]:
    """Return useful Case 2 scopes using the engine's taxonomy contract."""
    all_leaves = set(engine.leaves)
    return tuple(
        node
        for node, children in engine.hierarchy.items()
        if not engine.is_leaf(node)
        and len(children) >= 2
        and set(engine.leaf_descendants(node)) != all_leaves
    )


def _threshold(thresholds: Mapping[str, object], node: str, *, is_leaf: bool) -> float:
    default = DEFAULT_LEAF if is_leaf else DEFAULT_INTERNAL
    record = thresholds.get(node)
    if record is None:
        return default
    if isinstance(record, Mapping):
        return float(record.get("threshold", default))
    return float(record)


def is_case2_belief(
    belief: Mapping[str, object],
    engine: DSMassFunction,
    thresholds: Mapping[str, object],
    parents: Sequence[str] | None = None,
) -> bool:
    """Return whether a belief state satisfies the mutually exclusive Case 2."""
    if any(
        float(belief.get(leaf, 0.0)) >= _threshold(thresholds, leaf, is_leaf=True)
        for leaf in engine.leaves
    ):
        return False
    candidates = tuple(parents) if parents is not None else eligible_parents(engine)
    return any(
        float(belief.get(parent, 0.0)) >= _threshold(thresholds, parent, is_leaf=False)
        for parent in candidates
    )


def belief_trace(row: pd.Series) -> tuple[dict[str, float], ...]:
    """Parse every saved decision-state belief from one prediction row."""
    raw = row.get("belief_trace")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        raise ValueError(f"row_id={row.get('row_id')} has no belief_trace")
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, list) or not data:
        raise ValueError(f"row_id={row.get('row_id')} has an empty belief_trace")
    beliefs: list[dict[str, float]] = []
    for item in data:
        if not isinstance(item, Mapping) or not isinstance(item.get("belief"), Mapping):
            raise TypeError(f"row_id={row.get('row_id')} has malformed belief_trace")
        beliefs.append({str(k): float(v) for k, v in item["belief"].items()})
    return tuple(beliefs)


def initial_belief(row: pd.Series) -> dict[str, float]:
    """Return the pre-interaction belief used for the first decision."""
    return belief_trace(row)[0]


def canonical_decision_beliefs(row: pd.Series) -> tuple[dict[str, float], ...]:
    """Return canonical states at which another question could be selected.

    The trace contains the initial state plus one post-reply state per turn. If
    all turns are exhausted, the final state can only resolve or abstain; it
    cannot expose the row to another Case 2 question, so it is excluded.
    """
    trace = belief_trace(row)
    turns = int(row.get("turns", 0))
    if turns < 0 or len(trace) != turns + 1:
        raise ValueError(
            f"row_id={row.get('row_id')} has turns={turns} but "
            f"{len(trace)} belief states"
        )
    return trace[:turns]


def _subset_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    correct = frame["correct"].astype(bool)
    committed = (
        frame["status"].astype(str) == "committed"
        if "status" in frame
        else frame["predicted_intent"].notna()
    )
    turns = pd.to_numeric(frame.get("turns", 0), errors="coerce").fillna(0)
    return {
        "n": len(frame),
        "final_accuracy": float(correct.mean()) if len(frame) else float("nan"),
        "abstention_rate": float((~committed).mean()) if len(frame) else float("nan"),
        "mean_turns": float(turns.mean()) if len(frame) else float("nan"),
    }


def _same_initial_beliefs(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    for (_, left_row), (_, right_row) in zip(left.iterrows(), right.iterrows()):
        left_belief = initial_belief(left_row)
        right_belief = initial_belief(right_row)
        if left_belief.keys() != right_belief.keys():
            return False
        if not all(
            np.isclose(left_belief[node], right_belief[node], atol=1e-12, rtol=0.0)
            for node in left_belief
        ):
            return False
    return True


def compare_condition_pair(
    leaf_only_csv: Path,
    all_nodes_csv: Path,
    thresholds: Mapping[str, object],
    engine: DSMassFunction,
) -> dict[str, object]:
    """Compare aligned conditions on the initial Case-2-eligible slice."""
    left = pd.read_csv(leaf_only_csv).sort_values("row_id").reset_index(drop=True)
    right = pd.read_csv(all_nodes_csv).sort_values("row_id").reset_index(drop=True)
    if left["row_id"].duplicated().any() or right["row_id"].duplicated().any():
        raise ValueError("row_id must be unique within each predictions.csv")
    if left["row_id"].tolist() != right["row_id"].tolist():
        raise ValueError(f"row_id sets differ: {leaf_only_csv} vs {all_nodes_csv}")
    if not _same_initial_beliefs(left, right):
        raise ValueError("paired conditions do not share identical initial beliefs")

    parents = eligible_parents(engine)
    initial_flags = np.asarray(
        [
            is_case2_belief(initial_belief(row), engine, thresholds, parents)
            for _, row in left.iterrows()
        ],
        dtype=bool,
    )
    trajectory_flags = np.asarray(
        [
            any(
                is_case2_belief(belief, engine, thresholds, parents)
                for belief in canonical_decision_beliefs(row)
            )
            for _, row in left.iterrows()
        ],
        dtype=bool,
    )
    if np.any(initial_flags & ~trajectory_flags):
        raise AssertionError(
            "initial Case 2 eligibility must imply trajectory eligibility"
        )

    initial_left = left.loc[initial_flags]
    initial_right = right.loc[initial_flags]
    leaf_metrics = _subset_metrics(initial_left)
    all_metrics = _subset_metrics(initial_right)
    result: dict[str, object] = {
        "initial_eligible_n": int(initial_flags.sum()),
        "ever_eligible_n": int(trajectory_flags.sum()),
        "later_only_eligible_n": int((trajectory_flags & ~initial_flags).sum()),
        "total_n": len(left),
        "leaf_only": leaf_metrics,
        "all_nodes": all_metrics,
    }

    if initial_flags.any():
        mcnemar = mcnemar_exact(
            initial_left["correct"].astype(int).tolist(),
            initial_right["correct"].astype(int).tolist(),
        )
        result.update(
            {
                "leaf_only_only_correct": mcnemar.a_only_correct,
                "all_nodes_only_correct": mcnemar.b_only_correct,
                "mcnemar_p": mcnemar.p_value,
                "delta_final_accuracy": float(all_metrics["final_accuracy"])
                - float(leaf_metrics["final_accuracy"]),
                "delta_abstention_rate": float(all_metrics["abstention_rate"])
                - float(leaf_metrics["abstention_rate"]),
                "delta_mean_turns": float(all_metrics["mean_turns"])
                - float(leaf_metrics["mean_turns"]),
            }
        )

    never_flags = ~trajectory_flags
    invariant_columns = tuple(
        column
        for column in (
            "predicted_intent",
            "status",
            "turns",
            "option_sets",
            "responses",
            "scopes",
        )
        if column in left and column in right
    )
    left_invariant = (
        left.loc[never_flags, invariant_columns].fillna("<MISSING>").astype(str)
    )
    right_invariant = (
        right.loc[never_flags, invariant_columns].fillna("<MISSING>").astype(str)
    )
    changed = (left_invariant.to_numpy() != right_invariant.to_numpy()).any(axis=1)
    result["never_eligible_n"] = int(never_flags.sum())
    result["never_eligible_changed"] = int(changed.sum())
    return result


def _condition_key(condition: str) -> tuple[str, str, str, str, str]:
    parts = tuple(condition.split("--"))
    if len(parts) != 5:
        raise ValueError(f"unexpected hybrid condition identity: {condition}")
    return parts  # type: ignore[return-value]


def _single(records, *, scope: str, responder: str):
    matches = [
        record
        for record in records
        if _condition_key(record.condition)
        == ("hierarchy", "hcd", scope, responder, record.mode)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one hierarchy/hcd/{scope}/{responder} run; found {len(matches)}"
        )
    return matches[0]


def _aggregate(per_run: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed effects without pooling repeated test examples."""
    metrics = (
        "initial_eligible_rate",
        "leaf_only_acc",
        "all_nodes_acc",
        "delta_final_accuracy",
        "leaf_only_abstention",
        "all_nodes_abstention",
        "delta_abstention_rate",
        "leaf_only_mean_turns",
        "all_nodes_mean_turns",
        "delta_mean_turns",
    )
    rows: list[dict[str, object]] = []
    for (dataset, classifier), group in per_run.groupby(
        ["dataset", "classifier"], sort=True
    ):
        row: dict[str, object] = {
            "dataset": dataset,
            "classifier": classifier,
            "n_seeds": len(group),
            "initial_eligible_n_sum": int(group["initial_eligible_n"].sum()),
            "ever_eligible_n_sum": int(group["ever_eligible_n"].sum()),
            "never_eligible_changed_sum": int(group["never_eligible_changed"].sum()),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if not len(values):
                continue
            mean, sd, lower, upper = mean_t_interval(values)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_ci_lower"] = lower
            row[f"{metric}_ci_upper"] = upper
        rows.append(row)
    return pd.DataFrame(rows)


def analyse_experiment(
    experiment_root: Path,
    *,
    method: str,
    mode: str,
    dataset: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-run and seed-aggregated Case 2 tables."""
    from config.hierarchy_loader import load_hierarchy_from_json
    from src.experiments.reporting import discover_runs

    discovered = tuple(discover_runs(experiment_root))
    hybrids = tuple(
        record
        for record in discovered
        if (
            record.method == method
            and record.mode == mode
            and (dataset is None or record.dataset == dataset)
        )
    )
    coordinates = sorted(
        {(record.dataset, record.classifier, record.seed) for record in hybrids}
    )
    if not coordinates:
        raise ValueError(
            f"no complete {method}/{mode} hybrid runs under {experiment_root}"
        )
    b1_index = {
        (record.dataset, record.classifier, record.seed): record
        for record in discovered
        if record.method == "b1" and record.mode == mode
    }

    rows: list[dict[str, object]] = []
    for coordinate in coordinates:
        family = tuple(
            record
            for record in hybrids
            if (record.dataset, record.classifier, record.seed) == coordinate
        )
        responders = {
            _condition_key(record.condition)[3]
            for record in family
            if _condition_key(record.condition)[:2] == ("hierarchy", "hcd")
            and _condition_key(record.condition)[2] == "leaf_only"
        }
        if len(responders) != 1:
            raise ValueError(
                f"expected one canonical responder at {coordinate}; found {responders}"
            )
        responder = responders.pop()
        leaf = _single(family, scope="leaf_only", responder=responder)
        all_nodes = _single(family, scope="all_nodes", responder=responder)
        b1 = b1_index.get(coordinate)
        if b1 is None:
            raise ValueError(f"missing B1 artifact at {coordinate}")
        provenance = {
            (leaf.spec_sha256, leaf.source_sha256),
            (all_nodes.spec_sha256, all_nodes.source_sha256),
            (b1.spec_sha256, b1.source_sha256),
        }
        if len(provenance) != 1:
            raise ValueError(
                f"spec/source provenance mismatch at {coordinate}: {provenance}"
            )

        thresholds = json.loads(
            (b1.path / "thresholds.json").read_text(encoding="utf-8")
        )
        hierarchy = load_hierarchy_from_json(
            PROJECT_ROOT / "config/hierarchies" / f"{coordinate[0]}_hierarchy.json"
        )
        comparison = compare_condition_pair(
            leaf.path / "predictions.csv",
            all_nodes.path / "predictions.csv",
            thresholds,
            DSMassFunction.for_hierarchy(hierarchy),
        )
        leaf_metrics = comparison["leaf_only"]
        all_metrics = comparison["all_nodes"]
        assert isinstance(leaf_metrics, dict) and isinstance(all_metrics, dict)
        rows.append(
            {
                "dataset": coordinate[0],
                "classifier": coordinate[1],
                "seed": coordinate[2],
                "responder": responder,
                "initial_eligible_n": comparison["initial_eligible_n"],
                "ever_eligible_n": comparison["ever_eligible_n"],
                "later_only_eligible_n": comparison["later_only_eligible_n"],
                "never_eligible_n": comparison["never_eligible_n"],
                "total_n": comparison["total_n"],
                "initial_eligible_rate": int(comparison["initial_eligible_n"])
                / int(comparison["total_n"]),
                "leaf_only_acc": leaf_metrics["final_accuracy"],
                "all_nodes_acc": all_metrics["final_accuracy"],
                "delta_final_accuracy": comparison.get("delta_final_accuracy"),
                "leaf_only_abstention": leaf_metrics["abstention_rate"],
                "all_nodes_abstention": all_metrics["abstention_rate"],
                "delta_abstention_rate": comparison.get("delta_abstention_rate"),
                "leaf_only_mean_turns": leaf_metrics["mean_turns"],
                "all_nodes_mean_turns": all_metrics["mean_turns"],
                "delta_mean_turns": comparison.get("delta_mean_turns"),
                "leaf_only_only_correct": comparison.get("leaf_only_only_correct"),
                "all_nodes_only_correct": comparison.get("all_nodes_only_correct"),
                "mcnemar_p": comparison.get("mcnemar_p"),
                "never_eligible_changed": comparison["never_eligible_changed"],
                "spec_sha256": leaf.spec_sha256,
                "source_sha256": leaf.source_sha256,
            }
        )

    per_run = pd.DataFrame(rows).sort_values(
        ["dataset", "classifier", "seed"], ignore_index=True
    )
    per_run["mcnemar_p_holm"] = np.nan
    finite = pd.to_numeric(per_run["mcnemar_p"], errors="coerce").notna()
    if finite.any():
        per_run.loc[finite, "mcnemar_p_holm"] = holm_bonferroni(
            per_run.loc[finite, "mcnemar_p"].astype(float).tolist()
        )
    return per_run, _aggregate(per_run)


def _selftest() -> int:
    """Exercise taxonomy and eligibility logic without reading artifacts."""
    hierarchy = {
        "Card Issues": ["card_arrival", "card_activation", "card_expiry"],
        "card_arrival": [],
        "card_activation": [],
        "card_expiry": [],
        "Money Transfer": ["mt_in", "mt_out"],
        "mt_in": [],
        "mt_out": [],
    }
    engine = DSMassFunction.for_hierarchy(hierarchy)
    assert set(eligible_parents(engine)) == {"Card Issues", "Money Transfer"}
    thresholds = {node: {"threshold": 0.35} for node in engine.leaves}
    thresholds.update({node: {"threshold": 0.45} for node in eligible_parents(engine)})

    case2 = engine.compute_belief(
        {
            "card_arrival": 0.18,
            "card_activation": 0.17,
            "card_expiry": 0.15,
            "mt_in": 0.30,
            "mt_out": 0.20,
        }
    )
    assert is_case2_belief(case2, engine, thresholds)
    case1 = dict(case2, card_arrival=0.40)
    assert not is_case2_belief(case1, engine, thresholds)

    rooted = dict(hierarchy, ROOT=["Card Issues", "Money Transfer"])
    rooted_engine = DSMassFunction.for_hierarchy(rooted)
    assert "ROOT" not in eligible_parents(rooted_engine)
    assert "Card Issues" in eligible_parents(rooted_engine)

    pass_through = {
        "Card Payments": ["Payment Problems"],
        "Payment Problems": ["p1", "p2"],
        "p1": [],
        "p2": [],
        "Cash": ["c1", "c2"],
        "c1": [],
        "c2": [],
    }
    pass_engine = DSMassFunction.for_hierarchy(pass_through)
    assert "Card Payments" not in eligible_parents(pass_engine)
    assert "Payment Problems" in eligible_parents(pass_engine)
    print("SELFTEST PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run eligibility checks and exit; no artifacts are read.",
    )
    parser.add_argument(
        "--experiment-root",
        type=Path,
        help="Path to outputs/research_runs/<experiment_id>.",
    )
    parser.add_argument("--method", default="bgc_k5", choices=("bgc_k1", "bgc_k5"))
    parser.add_argument("--mode", default="full", choices=("full", "smoke"))
    parser.add_argument(
        "--dataset",
        default=None,
        help="Restrict the diagnostic to one dataset for a checkpoint report.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <experiment-root>/_reports/<mode>.",
    )
    args = parser.parse_args()

    if args.selftest:
        return _selftest()
    if args.experiment_root is None:
        parser.error("--experiment-root is required unless --selftest is used")

    per_run, aggregate = analyse_experiment(
        args.experiment_root.resolve(),
        method=args.method,
        mode=args.mode,
        dataset=args.dataset,
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else args.experiment_root.resolve() / "_reports" / args.mode
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    per_run_path = output_dir / "case2_isolation_by_run.csv"
    aggregate_path = output_dir / "case2_isolation_summary.csv"
    per_run.to_csv(per_run_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    print(per_run.to_string(index=False))
    print(f"\nwrote {per_run_path}")
    print(f"wrote {aggregate_path}")
    if int(per_run["never_eligible_changed"].sum()):
        raise AssertionError(
            "leaf_only and all_nodes changed rows with no Case 2 opportunity on "
            "the canonical trajectory"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
