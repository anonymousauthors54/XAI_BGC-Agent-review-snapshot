#!/usr/bin/env python3
"""Build benchmark and paired-ablation tables from immutable artifacts."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(PROJECT_ROOT / ".cache" / "matplotlib"),
)

from src.experiments.reporting import (
    discover_runs,
    is_primary_record,
    write_report_tables,
)
from src.experiments.spec import load_experiment_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        type=Path,
        default=PROJECT_ROOT / "config/experiments/final.yaml",
    )
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--reference-method", default="bgc_k5")
    parser.add_argument(
        "--reference-condition-contains",
        default=None,
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Restrict the report to one dataset for a checkpoint report.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help=(
            "Report only paper-facing primary conditions; retain completed "
            "mechanism variants as exploratory artifacts outside this report."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    spec = load_experiment_spec(args.spec)
    reference_condition = args.reference_condition_contains
    if reference_condition is None:
        threshold_scope = (
            "all_nodes"
            if spec.raw["hybrid"]["include_internal_thresholds"]
            else "leaf_only"
        )
        reference_condition = f"hierarchy--hcd--{threshold_scope}"
    experiment_root = PROJECT_ROOT / spec.output_root / spec.experiment_id
    records = discover_runs(experiment_root)
    mode = "smoke" if args.include_smoke else "full"
    selected = tuple(
        record
        for record in records
        if (
            record.mode == mode
            and record.spec_sha256 == spec.digest
            and (args.dataset is None or record.dataset == args.dataset)
        )
    )
    excluded = len(records) - len(selected)
    if args.primary_only:
        selected = tuple(
            record
            for record in selected
            if is_primary_record(record, canonical_hybrid_condition=reference_condition)
        )
    output_dir = args.output_dir or experiment_root / "_reports" / mode
    metrics = spec.raw["metrics"]
    paths = write_report_tables(
        selected,
        output_dir,
        reference_method=args.reference_method,
        reference_condition_contains=reference_condition,
        bootstrap_samples=int(metrics["paired_bootstrap_samples"]),
        confidence_level=float(metrics["confidence_level"]),
        seed=int(spec.random_seeds[0]),
    )
    scope = f" dataset={args.dataset}" if args.dataset else ""
    print(f"COMPLETE {len(selected)} runs{scope} -> {output_dir}")
    print(f"EXCLUDED {excluded} runs with another mode or spec digest")
    if args.primary_only:
        print("SCOPE primary matrix only; completed mechanism variants excluded")
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
