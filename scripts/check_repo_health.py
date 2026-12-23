#!/usr/bin/env python3
"""Fast repository and dataset-contract checks for XAI_BGC-Agent.

The default mode is offline: it validates local JSON assets and dataset
adapters without importing the heavyweight ML stack. Use ``--dependencies``
and ``--load-datasets`` for progressively broader environment checks.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_config import DATASET_CONFIGS, SUPPORTED_DATASETS
from src.streamlit_app.final_artifacts import find_final_artifacts

CORE_DEPENDENCIES = {
    "datasets": "datasets",
    "sentence-transformers": "sentence_transformers",
    "scikit-learn": "sklearn",
    "scipy": "scipy",
    "statsmodels": "statsmodels",
    "MAPIE": "mapie",
    "numpy": "numpy",
    "pandas": "pandas",
}
OPTIONAL_DEPENDENCIES = {
    "OpenAI": "openai",
    "python-dotenv": "dotenv",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "Plotly": "plotly",
    "Streamlit": "streamlit",
    "PyGithub": "github",
    "openpyxl": "openpyxl",
}


def _fail(errors: list[str], message: str) -> None:
    errors.append(message)
    print(f"FAIL  {message}")


def _check_cycles(hierarchy: dict[str, list[str]]) -> list[str]:
    errors: list[str] = []
    visited: set[str] = set()
    active: set[str] = set()

    def visit(node: str) -> None:
        if node in active:
            errors.append(f"cycle through {node!r}")
            return
        if node in visited:
            return
        active.add(node)
        for child in hierarchy.get(node, []):
            visit(child)
        active.remove(node)
        visited.add(node)

    for node in hierarchy:
        visit(node)
    return errors


def check_local_dataset_contract(
    dataset: str,
    *,
    require_final_artifacts: bool = False,
    classifier: str = "rbf_svm",
    seed: int = 42,
) -> list[str]:
    errors: list[str] = []
    hierarchy_path = ROOT / "config" / "hierarchies" / f"{dataset}_hierarchy.json"
    intents_path = ROOT / "config" / "hierarchies" / f"{dataset}_intents.json"

    for path in (hierarchy_path, intents_path):
        if not path.is_file():
            _fail(errors, f"{dataset}: missing {path.relative_to(ROOT)}")
    if errors:
        return errors

    hierarchy = json.loads(hierarchy_path.read_text(encoding="utf-8"))
    intents = json.loads(intents_path.read_text(encoding="utf-8"))
    nodes = set(hierarchy)
    children = [child for values in hierarchy.values() for child in values]
    child_set = set(children)

    if any(not isinstance(values, list) for values in hierarchy.values()):
        _fail(errors, f"{dataset}: hierarchy children must be lists")
    missing_child_nodes = child_set - nodes
    if missing_child_nodes:
        _fail(
            errors,
            f"{dataset}: children missing as nodes: {sorted(missing_child_nodes)}",
        )
    multiple_parents = sorted(
        {child for child in child_set if children.count(child) > 1}
    )
    if multiple_parents:
        _fail(errors, f"{dataset}: nodes with multiple parents: {multiple_parents}")
    for cycle_error in _check_cycles(hierarchy):
        _fail(errors, f"{dataset}: {cycle_error}")
    if nodes != set(intents):
        _fail(
            errors,
            f"{dataset}: intent descriptions differ from hierarchy "
            f"(missing={sorted(nodes - set(intents))}, extra={sorted(set(intents) - nodes)})",
        )
    leaves = {node for node, values in hierarchy.items() if not values}
    roots = nodes - child_set
    output_root = Path(
        os.getenv(
            "XAI_BGC_OUTPUT_ROOT",
            str(ROOT / "outputs" / "research_runs" / "xai_bgc_final_seed42"),
        )
    )
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    artifacts = find_final_artifacts(
        output_root,
        dataset=dataset,
        classifier=classifier,
        seed=seed,
    )
    if require_final_artifacts and artifacts is None:
        _fail(
            errors,
            f"{dataset}: final seed-{seed:05d}/{classifier} B1 artifacts are missing",
        )
    if not errors:
        print(
            f"PASS  {dataset}: {len(nodes)} nodes, {len(leaves)} leaves, "
            f"{len(roots)} roots, hierarchy assets aligned"
        )
        if artifacts is None:
            print(
                f"WARN  {dataset}: final seed-{seed:05d}/{classifier} artifacts not completed"
            )
        else:
            print(
                f"PASS  {dataset}: final B1 artifacts available at {artifacts.run_dir}"
            )
    return errors


def check_dependencies() -> list[str]:
    errors: list[str] = []
    for required, module in CORE_DEPENDENCIES.items():
        if importlib.util.find_spec(module) is None:
            _fail(errors, f"dsagent missing required dependency: {required}")
    missing_optional = [
        name
        for name, module in OPTIONAL_DEPENDENCIES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing_optional:
        print(
            f"WARN  optional/API/UI dependencies missing: {', '.join(missing_optional)}"
        )
    if not errors:
        print("PASS  required Python dependencies are importable")
    return errors


def load_dataset_contracts(datasets: Iterable[str]) -> list[str]:
    from src.data.data_loader import DataLoader

    errors: list[str] = []
    for dataset in datasets:
        config = DATASET_CONFIGS[dataset]
        try:
            loader = DataLoader(dataset)
            loaded = loader.load()
            hierarchy = json.loads(
                (
                    ROOT / "config" / "hierarchies" / f"{dataset}_hierarchy.json"
                ).read_text()
            )
            leaves = {node for node, values in hierarchy.items() if not values}
            for logical_split, expected_n in config.expected_split_sizes.items():
                if logical_split not in {"train", "test", "validation"}:
                    continue
                texts, labels, _ = loader.get_split_data(logical_split)
                if len(texts) != expected_n:
                    _fail(
                        errors,
                        f"{dataset}/{logical_split}: {len(texts)} rows, expected {expected_n}",
                    )
                unknown = set(labels) - leaves
                if unknown:
                    _fail(
                        errors,
                        f"{dataset}/{logical_split}: labels absent from hierarchy: {sorted(unknown)}",
                    )
            print(f"PASS  {dataset}: loaded source splits {list(loaded)}")
        except Exception as exc:  # noqa: BLE001 - diagnostic CLI continues per dataset
            _fail(errors, f"{dataset}: dataset load failed: {exc}")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=(*SUPPORTED_DATASETS, "all"),
        default="all",
        help="Dataset contract to check (default: all)",
    )
    parser.add_argument(
        "--dependencies",
        action="store_true",
        help="Fail when required benchmark packages are not importable",
    )
    parser.add_argument(
        "--load-datasets",
        action="store_true",
        help="Download/load datasets and validate row counts and hierarchy labels",
    )
    parser.add_argument(
        "--require-final-artifacts",
        action="store_true",
        help="Fail unless the selected final seed/classifier B1 artifacts exist",
    )
    parser.add_argument("--classifier", default="rbf_svm")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    datasets = SUPPORTED_DATASETS if args.dataset == "all" else (args.dataset,)
    errors = [
        error
        for dataset in datasets
        for error in check_local_dataset_contract(
            dataset,
            require_final_artifacts=args.require_final_artifacts,
            classifier=args.classifier,
            seed=args.seed,
        )
    ]
    if args.dependencies:
        errors.extend(check_dependencies())
    if args.load_datasets and not errors:
        errors.extend(load_dataset_contracts(datasets))
    print(
        f"\nHealth check: {'FAILED' if errors else 'PASSED'} ({len(errors)} error(s))"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
