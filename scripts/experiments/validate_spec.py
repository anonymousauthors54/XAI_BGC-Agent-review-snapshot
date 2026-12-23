#!/usr/bin/env python3
"""Validate and fingerprint a versioned research experiment definition."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import load_experiment_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "spec",
        nargs="?",
        type=Path,
        default=PROJECT_ROOT / "config/experiments/final.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = load_experiment_spec(args.spec)
    print(f"VALID experiment_id={spec.experiment_id}")
    print(f"project_version={spec.project_version}")
    print(f"datasets={','.join(spec.datasets)}")
    print(f"classifiers={','.join(spec.classifiers)}")
    print(f"methods={','.join(spec.methods)}")
    print(f"spec_sha256={spec.digest}")


if __name__ == "__main__":
    main()
