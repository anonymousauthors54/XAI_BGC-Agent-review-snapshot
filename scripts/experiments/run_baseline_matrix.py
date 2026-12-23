#!/usr/bin/env python3
"""Run the configured B2--B5 baseline matrix from shared B1 evidence."""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("b2", "b3", "b4", "b4_selected", "b5", "b5_top3"),
    )
    parser.add_argument("--target-coverage", type=float)
    parser.add_argument(
        "--direct-classifier-model",
        help="Override llm.direct_classifier_model for B5 only.",
    )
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
    from src.experiments.evidence import load_backbone_evidence
    from src.experiments.spec import load_experiment_spec

    spec = load_experiment_spec(args.spec)
    datasets = tuple(args.datasets or spec.datasets)
    classifiers = tuple(args.classifiers or spec.classifiers)
    seeds = tuple(args.seeds or spec.random_seeds)
    methods = tuple(args.methods or ("b2", "b3", "b4", "b4_selected", "b5", "b5_top3"))
    completed = 0
    for dataset in datasets:
        for classifier in classifiers:
            for seed in seeds:
                evidence = load_backbone_evidence(
                    project_root=PROJECT_ROOT,
                    spec=spec,
                    dataset=dataset,
                    classifier_type=classifier,
                    seed=seed,
                    smoke=args.smoke,
                )
                target_coverage = args.target_coverage
                if "b2" in methods and target_coverage is None:
                    threshold_scope = (
                        "all_nodes"
                        if spec.raw["hybrid"]["include_internal_thresholds"]
                        else "leaf_only"
                    )
                    target_coverage = _bgc_coverage(
                        evidence.run_dir,
                        smoke=args.smoke,
                        threshold_scope=threshold_scope,
                    )
                coordinates = [
                    (method, None)
                    for method in methods
                    if method not in {"b4", "b4_selected"}
                ]
                if "b4" in methods:
                    coordinates.extend(
                        ("b4", float(alpha))
                        for alpha in spec.raw["baselines"]["b4_alphas"]
                    )
                if "b4_selected" in methods:
                    coordinates.append(("b4_selected", None))
                for method, alpha in coordinates:
                    experiment = BaselineExperiment(
                        project_root=PROJECT_ROOT,
                        spec=spec,
                        dataset=dataset,
                        classifier_type=classifier,
                        seed=seed,
                        method=method,
                        smoke=args.smoke,
                        use_openai=args.use_openai,
                        direct_classifier_model=args.direct_classifier_model,
                        alpha=alpha,
                        target_coverage=target_coverage,
                        evidence=evidence,
                    )
                    path = experiment.run(resume=args.resume)
                    completed += 1
                    print(f"COMPLETE {path.relative_to(PROJECT_ROOT)}")
    print(f"BASELINE MATRIX COMPLETE: {completed} conditions")
    return 0


def _bgc_coverage(backbone_dir: Path, *, smoke: bool, threshold_scope: str) -> float:
    seed_dir = backbone_dir.parents[1]
    suffix = "--smoke" if smoke else "--full"
    matches = tuple(
        seed_dir.glob(
            f"bgc_k5/hierarchy--hcd--{threshold_scope}--*{suffix}/metrics.json"
        )
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            "B2 coverage matching requires exactly one canonical BGC K=5 result; "
            "run the hybrid matrix first or pass --target-coverage"
        )
    return float(json.loads(matches[0].read_text(encoding="utf-8"))["coverage"])


if __name__ == "__main__":
    raise SystemExit(main())
