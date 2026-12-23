#!/usr/bin/env python3
"""Run the opt-in LLM B5 clarification matrix at K=1 and K=5."""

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
        "--spec", type=Path, default=PROJECT_ROOT / "config/experiments/final.yaml"
    )
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--classifiers", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--turns", nargs="+", type=int, default=(1, 5))
    parser.add_argument(
        "--model", required=True, help="Strong B5 classifier/questioner"
    )
    parser.add_argument(
        "--direct-classifier-model",
        help="Model used by direct B5; must match --model.",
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

    from src.experiments.b5_clarification import B5ClarificationExperiment
    from src.experiments.evidence import load_backbone_evidence
    from src.experiments.spec import load_experiment_spec

    spec = load_experiment_spec(args.spec)
    datasets = tuple(args.datasets or spec.datasets)
    classifiers = tuple(args.classifiers or spec.classifiers)
    seeds = tuple(args.seeds or spec.random_seeds)
    direct_model = args.direct_classifier_model or str(
        spec.raw["llm"]["direct_classifier_model"]
    )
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
                for turns in args.turns:
                    experiment = B5ClarificationExperiment(
                        project_root=PROJECT_ROOT,
                        spec=spec,
                        dataset=dataset,
                        classifier_type=classifier,
                        seed=seed,
                        turns=turns,
                        controller_model=args.model,
                        direct_classifier_model=direct_model,
                        smoke=args.smoke,
                        use_openai=args.use_openai,
                        evidence=evidence,
                    )
                    path = experiment.run(resume=args.resume)
                    completed += 1
                    print(f"COMPLETE {path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"B5 CLARIFICATION MATRIX COMPLETE: {completed} conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
