#!/usr/bin/env python3
"""Run one versioned BGC hybrid or mechanism-ablation condition."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        type=Path,
        default=PROJECT_ROOT / "config/experiments/final.yaml",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--turns", type=int, choices=(1, 5), required=True)
    parser.add_argument("--combiner", default="hcd")
    parser.add_argument(
        "--question-policy",
        choices=("hierarchy", "flat_top_k"),
        default="hierarchy",
    )
    threshold_group = parser.add_mutually_exclusive_group()
    threshold_group.add_argument("--include-internal-thresholds", action="store_true")
    threshold_group.add_argument("--leaf-thresholds-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--use-openai", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--row-ids", nargs="+", type=int)
    parser.add_argument("--run-label", choices=("pilot",))
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument(
        "--backbone-artifact-dir",
        type=Path,
        help="read-only archived full B1 artifact directory",
    )
    parser.add_argument(
        "--backbone-cache-root",
        type=Path,
        help="embedding-cache root belonging to --backbone-artifact-dir",
    )
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.hf_home:
        os.environ["HF_HOME"] = str(args.hf_home.resolve())
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    from src.experiments.hybrid_run import HybridExperiment
    from src.experiments.spec import load_experiment_spec

    spec = load_experiment_spec(args.spec)
    include_internal_thresholds = bool(
        spec.raw["hybrid"]["include_internal_thresholds"]
    )
    if args.include_internal_thresholds:
        include_internal_thresholds = True
    elif args.leaf_thresholds_only:
        include_internal_thresholds = False
    experiment = HybridExperiment(
        project_root=PROJECT_ROOT,
        spec=spec,
        dataset=args.dataset,
        classifier_type=args.classifier,
        seed=args.seed,
        turns=args.turns,
        combiner=args.combiner,
        question_policy=args.question_policy,
        include_internal_thresholds=include_internal_thresholds,
        smoke=args.smoke,
        use_openai=args.use_openai,
        row_ids=args.row_ids,
        run_label=args.run_label,
        backbone_artifact_dir=args.backbone_artifact_dir,
        backbone_cache_root=args.backbone_cache_root,
    )
    run_dir = experiment.run(resume=args.resume)
    print(f"COMPLETE {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
