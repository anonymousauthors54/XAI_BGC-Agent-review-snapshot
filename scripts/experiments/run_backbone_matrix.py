#!/usr/bin/env python3
"""Run the configured B1 backbone matrix with resumable immutable artifacts."""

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
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--classifiers", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--smoke", action="store_true")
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
    from src.experiments.backbone import BackboneExperiment, BackboneLimits
    from src.experiments.spec import load_experiment_spec

    spec = load_experiment_spec(args.spec)
    datasets = tuple(args.datasets or spec.datasets)
    classifiers = tuple(args.classifiers or spec.classifiers)
    seeds = tuple(args.seeds or spec.random_seeds)
    limits = BackboneLimits(train=500, test=100) if args.smoke else BackboneLimits()
    completed = 0
    for dataset in datasets:
        for classifier in classifiers:
            for seed in seeds:
                experiment = BackboneExperiment(
                    project_root=PROJECT_ROOT,
                    spec=spec,
                    dataset=dataset,
                    classifier_type=classifier,
                    seed=seed,
                    limits=limits,
                )
                path = experiment.run(resume=args.resume)
                completed += 1
                print(f"COMPLETE {path.relative_to(PROJECT_ROOT)}")
    print(f"BACKBONE MATRIX COMPLETE: {completed} conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
