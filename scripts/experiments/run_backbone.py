#!/usr/bin/env python3
"""Run leakage-free training, calibration, and B1 evaluation."""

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
        "--smoke",
        action="store_true",
        help="Use a class-balanced 500-row train and 100-row test subset.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--hf-home",
        type=Path,
        help="Optional Hugging Face cache root, set before loading data/models.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require all Hugging Face data and models to be cached.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.hf_home:
        os.environ["HF_HOME"] = str(args.hf_home.resolve())
    if args.offline:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

    from src.experiments.backbone import BackboneExperiment, BackboneLimits
    from src.experiments.spec import load_experiment_spec

    spec = load_experiment_spec(args.spec)
    limits = BackboneLimits(train=500, test=100) if args.smoke else BackboneLimits()
    experiment = BackboneExperiment(
        project_root=PROJECT_ROOT,
        spec=spec,
        dataset=args.dataset,
        classifier_type=args.classifier,
        seed=args.seed,
        limits=limits,
    )
    run_dir = experiment.run(resume=args.resume)
    print(f"COMPLETE {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
