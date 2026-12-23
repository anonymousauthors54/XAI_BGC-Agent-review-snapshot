#!/usr/bin/env python3
"""Run the K=5 combination-rule ablation matrix against archived B1 evidence."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--backbone-root", type=Path, required=True)
    parser.add_argument("--backbone-cache-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--classifiers", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--combiners", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-openai", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate inputs and print commands without executing them",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.hf_home:
        os.environ["HF_HOME"] = str(args.hf_home.resolve())
    if args.offline:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

    from src.experiments.spec import load_experiment_spec

    spec = load_experiment_spec(args.spec)
    datasets = tuple(args.datasets or spec.datasets)
    classifiers = tuple(args.classifiers or spec.classifiers)
    combiners = tuple(args.combiners or spec.combination_rules)
    unknown = sorted(set(combiners).difference(spec.combination_rules))
    if unknown:
        raise ValueError(f"Combiners are not enabled by the spec: {unknown}")

    backbone_root = args.backbone_root.expanduser().resolve()
    backbone_cache_root = args.backbone_cache_root.expanduser().resolve()
    for dataset in datasets:
        for classifier in classifiers:
            path = (
                backbone_root
                / dataset
                / classifier
                / f"seed-{args.seed:05d}"
                / "b1"
                / "full"
            )
            if not (path / "manifest.json").is_file():
                raise FileNotFoundError(f"Archived B1 manifest not found: {path}")

    completed = 0
    failures: list[dict[str, str | int]] = []
    log_root = (
        PROJECT_ROOT
        / spec.output_root
        / spec.experiment_id
        / "_orchestration_logs"
        / "combination_rule_ablation"
    )
    for dataset in datasets:
        for classifier in classifiers:
            backbone_dir = (
                backbone_root
                / dataset
                / classifier
                / f"seed-{args.seed:05d}"
                / "b1"
                / "full"
            )
            for combiner in combiners:
                command = [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/experiments/run_hybrid.py"),
                    "--spec",
                    str(args.spec.resolve()),
                    "--dataset",
                    dataset,
                    "--classifier",
                    classifier,
                    "--seed",
                    str(args.seed),
                    "--turns",
                    "5",
                    "--combiner",
                    combiner,
                    "--question-policy",
                    "hierarchy",
                    "--backbone-artifact-dir",
                    str(backbone_dir),
                    "--backbone-cache-root",
                    str(backbone_cache_root),
                ]
                if args.resume:
                    command.append("--resume")
                if args.use_openai:
                    command.append("--use-openai")
                if args.offline:
                    command.append("--offline")
                if args.hf_home:
                    command.extend(["--hf-home", str(args.hf_home.resolve())])
                log_path = log_root / (
                    f"{dataset}__{classifier}__seed-{args.seed:05d}__{combiner}.log"
                )
                log_path.parent.mkdir(parents=True, exist_ok=True)
                print(
                    f"RUN {dataset}/{classifier}/seed-{args.seed:05d} "
                    f"combiner={combiner} log={log_path}"
                )
                if args.dry_run:
                    print("  COMMAND:", " ".join(command))
                    completed += 1
                    continue
                with log_path.open("w", encoding="utf-8") as handle:
                    result = subprocess.run(
                        command,
                        env=os.environ.copy(),
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        check=False,
                    ).returncode
                if result != 0:
                    failures.append(
                        {
                            "dataset": dataset,
                            "classifier": classifier,
                            "combiner": combiner,
                            "exit_code": result,
                            "log_path": str(log_path),
                        }
                    )
                else:
                    completed += 1
        print(f"--- cost checkpoint: finished {dataset} ---")

    if failures:
        print(f"FAILED CONDITIONS: {len(failures)}")
        for failure in failures:
            print(failure)
        return 1
    print(f"COMBINATION-RULE ABLATION COMPLETE: {completed} conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
