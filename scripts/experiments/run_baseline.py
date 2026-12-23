#!/usr/bin/env python3
"""Run one versioned B2, B3, or B4 baseline condition."""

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
    parser.add_argument(
        "--method",
        choices=("b2", "b3", "b4", "b4_selected", "b5", "b5_top3"),
        required=True,
    )
    parser.add_argument(
        "--direct-classifier-model",
        help="Override llm.direct_classifier_model for B5 only.",
    )
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--target-coverage", type=float)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--use-openai", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.hf_home:
        os.environ["HF_HOME"] = str(args.hf_home.resolve())
    if args.offline:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    from src.experiments.baseline_run import BaselineExperiment
    from src.experiments.spec import load_experiment_spec

    experiment = BaselineExperiment(
        project_root=PROJECT_ROOT,
        spec=load_experiment_spec(args.spec),
        dataset=args.dataset,
        classifier_type=args.classifier,
        seed=args.seed,
        method=args.method,
        smoke=args.smoke,
        use_openai=args.use_openai,
        direct_classifier_model=args.direct_classifier_model,
        alpha=args.alpha,
        target_coverage=args.target_coverage,
    )
    run_dir = experiment.run(resume=args.resume)
    print(f"COMPLETE {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
