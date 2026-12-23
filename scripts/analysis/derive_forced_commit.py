#!/usr/bin/env python3
"""Derive a forced-commit sensitivity arm from completed BGC artifacts.

This command is deliberately offline.  It never calls an LLM and never edits
the source prediction files.  Canonical committed rows are copied with their
original decision; only rows that ended unresolved at the turn budget receive
the deterministic highest-leaf-belief commitment.  The output is written to a
separate experiment tree and is therefore an ablation, not a replacement for
canonical committed ignorance.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _leaf_nodes(hierarchy: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """Return leaf labels in deterministic order from a hierarchy mapping."""
    return tuple(sorted(node for node, children in hierarchy.items() if not children))


def _belief_trace(row: Mapping[str, Any]) -> list[dict[str, float]]:
    raw = row.get("belief_trace")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        raise ValueError(f"row_id={row.get('row_id')} has no belief_trace")
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, list) or not value:
        raise ValueError(f"row_id={row.get('row_id')} has an empty belief_trace")
    trace: list[dict[str, float]] = []
    for item in value:
        if not isinstance(item, Mapping) or not isinstance(item.get("belief"), Mapping):
            raise TypeError(f"row_id={row.get('row_id')} has malformed belief_trace")
        trace.append(
            {str(key): float(amount) for key, amount in item["belief"].items()}
        )
    return trace


def _thresholds(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"threshold artifact is not a mapping: {path}")
    result: dict[str, float] = {}
    for node, record in raw.items():
        value = record.get("threshold") if isinstance(record, Mapping) else record
        result[str(node)] = float(value)
    return result


def _forced_leaf(
    belief: Mapping[str, float], leaves: Sequence[str]
) -> tuple[str, float]:
    """Select the highest leaf, breaking ties by ascending label."""
    if not leaves:
        raise ValueError("hierarchy contains no leaves")
    selected = min(leaves, key=lambda leaf: (-float(belief.get(leaf, 0.0)), leaf))
    return selected, float(belief.get(selected, 0.0))


def validate_canonical_rows(
    frame: pd.DataFrame,
    thresholds: Mapping[str, float],
    leaves: Sequence[str],
    *,
    confidence_tolerance: float = 1e-9,
) -> dict[str, int]:
    """Validate the four canonical commit invariants before deriving rows."""
    committed = frame[frame["status"].astype(str) == "committed"]
    counts = {
        "committed_rows": len(committed),
        "c1_pred_is_leaf_failures": 0,
        "c2_bel_ge_thr_failures": 0,
        "c3_exactly_one_passes_failures": 0,
        "c4_conf_eq_belief_failures": 0,
    }
    leaf_set = set(leaves)
    for _, row in committed.iterrows():
        trace = _belief_trace(row)
        belief = trace[-1]
        prediction = row.get("predicted_intent")
        if prediction not in leaf_set:
            counts["c1_pred_is_leaf_failures"] += 1
            continue
        if float(belief.get(str(prediction), 0.0)) < float(thresholds[str(prediction)]):
            counts["c2_bel_ge_thr_failures"] += 1
        passing = [
            leaf
            for leaf in leaves
            if float(belief.get(leaf, 0.0)) >= float(thresholds[leaf])
        ]
        if len(passing) != 1:
            counts["c3_exactly_one_passes_failures"] += 1
        confidence = float(row["confidence"])
        if abs(confidence - float(belief[str(prediction)])) > confidence_tolerance:
            counts["c4_conf_eq_belief_failures"] += 1
    return counts


def derive_frame(
    frame: pd.DataFrame,
    *,
    thresholds: Mapping[str, float],
    leaves: Sequence[str],
    turn_budget: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Create one forced-commit frame and return its audit counts."""
    result = frame.copy()
    # A condition with only unresolved source predictions can be inferred as a
    # float column by pandas; cast before inserting string leaf labels.
    result["predicted_intent"] = result["predicted_intent"].astype(object)
    result["status"] = result["status"].astype(object)
    result["source_status"] = result["status"].astype(str)
    result["forced_commit_rule"] = None
    result["forced_commit_source_turn"] = pd.NA
    result["forced_commit_belief"] = pd.NA
    result["fallback_reason"] = result.get(
        "fallback_reason", pd.Series(pd.NA, index=result.index)
    )
    forced = 0
    for index, row in result.iterrows():
        if str(row["status"]) != "unresolved":
            continue
        turns = int(row["turns"])
        if turns != turn_budget:
            raise ValueError(
                f"row_id={row.get('row_id')} unresolved at turns={turns}, "
                f"expected budget={turn_budget}"
            )
        leaf, confidence = _forced_leaf(_belief_trace(row)[-1], leaves)
        result.at[index, "predicted_intent"] = leaf
        result.at[index, "confidence"] = confidence
        result.at[index, "correct"] = leaf == str(row["true_intent"])
        result.at[index, "status"] = "forced_commit"
        result.at[index, "fallback_reason"] = "turn_budget_exhausted"
        result.at[index, "forced_commit_rule"] = "final_leaf_belief_argmax"
        result.at[index, "forced_commit_source_turn"] = turn_budget
        result.at[index, "forced_commit_belief"] = confidence
        forced += 1
    return result, {
        "rows": len(result),
        "canonical_committed_rows": int((result["source_status"] == "committed").sum()),
        "forced_commit_rows": forced,
        "forced_commit_rate": forced / len(result) if len(result) else 0.0,
    }


def _find_conditions(input_root: Path) -> list[Path]:
    pattern = "*/**/bgc_k*/hierarchy--hcd--leaf_only--openai_customer_agent--full"
    return sorted(
        path
        for path in input_root.glob(pattern)
        if (path / "predictions.csv").is_file()
    )


def derive_condition(
    input_root: Path, output_root: Path, condition_dir: Path
) -> dict[str, Any]:
    relative = condition_dir.relative_to(input_root)
    parts = relative.parts
    dataset, classifier, seed, method = parts[:4]
    manifest = json.loads((condition_dir / "manifest.json").read_text(encoding="utf-8"))
    turn_budget = int(
        manifest.get("run", {}).get("turn_budget", method.removeprefix("bgc_k"))
    )
    b1_dir = condition_dir.parents[1] / "b1" / "full"
    thresholds = _thresholds(b1_dir / "thresholds.json")
    hierarchy_path = (
        PROJECT_ROOT / "config" / "hierarchies" / f"{dataset}_hierarchy.json"
    )
    hierarchy = json.loads(hierarchy_path.read_text(encoding="utf-8"))
    leaves = _leaf_nodes(hierarchy)
    missing = sorted(set(leaves) - set(thresholds))
    if missing:
        raise ValueError(
            f"{dataset}/{classifier}/{seed} missing thresholds for {missing[:5]}"
        )

    frame = pd.read_csv(condition_dir / "predictions.csv")
    validation = validate_canonical_rows(frame, thresholds, leaves)
    failures = sum(
        value for key, value in validation.items() if key.endswith("failures")
    )
    if failures:
        raise AssertionError(
            f"canonical invariant failure at {condition_dir}: {validation}"
        )
    derived, metrics = derive_frame(
        frame, thresholds=thresholds, leaves=leaves, turn_budget=turn_budget
    )
    destination = output_root / dataset / classifier / seed / method / "forced_commit"
    destination.mkdir(parents=True, exist_ok=True)
    derived.to_csv(destination / "predictions.csv", index=False)
    record = {
        "schema_version": 1,
        "artifact_type": "offline_forced_commit_ablation",
        "source_experiment_id": manifest["experiment_id"],
        "source_condition": str(relative),
        "source_manifest": str(condition_dir / "manifest.json"),
        "turn_budget": turn_budget,
        "forced_commit_rule": "final_leaf_belief_argmax",
        "canonical_invariants": validation,
        "metrics": metrics,
    }
    (destination / "manifest.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    conditions = _find_conditions(input_root)
    if not conditions:
        raise SystemExit(
            f"No completed canonical BGC conditions found under {input_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    records = [
        derive_condition(input_root, output_root, condition) for condition in conditions
    ]
    summary = {
        "schema_version": 1,
        "artifact_type": "offline_forced_commit_ablation",
        "source_experiment_id": records[0]["source_experiment_id"],
        "conditions": len(records),
        "forced_commit_rows": sum(
            record["metrics"]["forced_commit_rows"] for record in records
        ),
        "output_root": str(output_root),
    }
    (output_root / "SUMMARY.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
