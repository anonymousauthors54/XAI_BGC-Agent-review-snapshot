#!/usr/bin/env python3
"""Analyse the row-coordinate cases unresolved by the shared initial policy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import yaml

from scripts.analysis.generate_combination_ablation_tables import (
    CLASSIFIERS,
    DATASETS,
    RULES,
    load_conditions,
    load_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def bool_mask(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.map(lambda value: str(value).lower() in {"true", "1", "yes"})


def analyse_coordinate(
    frames: dict[str, pd.DataFrame],
    dataset: str,
    classifier: str,
) -> list[dict]:
    hcd = frames["hcd"].sort_values("row_id").reset_index(drop=True)
    scored = bool_mask(hcd["scored"])
    initial_return = hcd["returned"] & (hcd["turns"] == 0)
    initial_resolved = scored & initial_return
    for rule, frame in frames.items():
        current = frame.sort_values("row_id").reset_index(drop=True)
        if not current["row_id"].equals(hcd["row_id"]):
            raise ValueError(f"Row alignment differs for {dataset}/{classifier}/{rule}")
        if not bool_mask(current["scored"]).equals(scored):
            raise ValueError(f"Scored mask differs for {dataset}/{classifier}/{rule}")
        current_initial = (
            bool_mask(current["scored"]) & current["returned"] & (current["turns"] == 0)
        )
        if not current_initial.equals(initial_resolved):
            raise ValueError(
                f"Initial decision mask differs for {dataset}/{classifier}/{rule}"
            )
        if (
            not current.loc[initial_resolved, "predicted_intent"]
            .astype(str)
            .equals(hcd.loc[initial_resolved, "predicted_intent"].astype(str))
        ):
            raise ValueError(
                f"Initial predictions differ for {dataset}/{classifier}/{rule}"
            )

    unresolved = scored & ~initial_resolved
    rows: list[dict] = []
    for rule, frame in frames.items():
        current = frame.sort_values("row_id").reset_index(drop=True)
        correct = bool_mask(current["correct"])
        returned = current["returned"]
        unresolved_correct = correct & unresolved
        unresolved_returned = returned & unresolved
        n = int(unresolved.sum())
        n_returned = int(unresolved_returned.sum())
        n_correct = int(unresolved_correct.sum())
        rows.append(
            {
                "dataset": dataset,
                "classifier": classifier,
                "combiner": rule,
                "n_scored": int(scored.sum()),
                "n_initially_resolved": int(initial_resolved.sum()),
                "n_initially_unresolved": n,
                "initial_correct_n": int((correct & initial_resolved).sum()),
                "unresolved_returned_n": n_returned,
                "unresolved_correct_n": n_correct,
                "unresolved_finalacc": n_correct / n if n else None,
                "unresolved_accpred": n_correct / n_returned if n_returned else None,
                "unresolved_coverage": n_returned / n if n else None,
                "unresolved_abstention_rate": 1 - n_returned / n if n else None,
                "unresolved_mean_turns": float(current.loc[unresolved, "turns"].mean())
                if n
                else None,
            }
        )
    return rows


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    output: list[dict] = []
    for rule in RULES:
        subset = rows[rows["combiner"] == rule]
        n = int(subset["n_initially_unresolved"].sum())
        returned = int(subset["unresolved_returned_n"].sum())
        correct = int(subset["unresolved_correct_n"].sum())
        output.append(
            {
                "combiner": rule,
                "coordinates": len(subset),
                "n_initially_unresolved": n,
                "unresolved_correct_n": correct,
                "unresolved_returned_n": returned,
                "pooled_unresolved_finalacc_pct": 100 * correct / n if n else None,
                "pooled_unresolved_accpred_pct": 100 * correct / returned
                if returned
                else None,
                "pooled_unresolved_coverage_pct": 100 * returned / n if n else None,
                "pooled_unresolved_abstention_pct": 100 * (1 - returned / n)
                if n
                else None,
                "mean_coordinate_finalacc_pct": 100
                * subset["unresolved_finalacc"].mean(),
                "mean_coordinate_accpred_pct": 100
                * subset["unresolved_accpred"].dropna().mean(),
                "mean_coordinate_coverage_pct": 100
                * subset["unresolved_coverage"].mean(),
                "mean_unresolved_turns": subset["unresolved_mean_turns"].mean(),
            }
        )
    return pd.DataFrame(output)


def write_latex(path: Path, summary: pd.DataFrame) -> None:
    lines = [
        "% Generated from the completed combination-rule ablation.",
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        "Rule & $N_U$ & Correct$_U$ & Returned$_U$ & FinalAcc$_U$ & AccPred$_U$ & Cov.$_U$ & Abst.$_U$ & Turns$_U$ \\\\",
        r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        label = str(row.combiner).replace("_", r"\_")
        accpred = (
            "N/A"
            if pd.isna(row.pooled_unresolved_accpred_pct)
            else f"{row.pooled_unresolved_accpred_pct:.2f}"
        )
        lines.append(
            f"{label} & {row.n_initially_unresolved:,} & {row.unresolved_correct_n:,} & "
            f"{row.unresolved_returned_n:,} & {row.pooled_unresolved_finalacc_pct:.2f} & "
            f"{accpred} & {row.pooled_unresolved_coverage_pct:.2f} & "
            f"{row.pooled_unresolved_abstention_pct:.2f} & {row.mean_unresolved_turns:.3f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Supplementary analysis of row-coordinate cases that did not satisfy the shared initial commitment policy. $N_U$ is the scored unresolved denominator; FinalAcc$_U$ counts abstentions as incorrect, whereas AccPred$_U$ is conditional on returning an intent. Percentages are pooled across the ten dataset--classifier coordinates.}",
            r"\label{tab:combination_ablation_initially_unresolved}",
            r"\end{table*}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_outputs(experiment_root: Path, spec_path: Path, output_dir: Path) -> None:
    spec = yaml.safe_load(spec_path.resolve().read_text(encoding="utf-8"))
    policy = str(
        spec.get("data_protocol", {}).get(
            "unseen_test_label_policy", "report_and_score_incorrect"
        )
    )
    conditions, _provenance = load_conditions(experiment_root.resolve())
    rows: list[dict] = []
    for dataset in DATASETS:
        for classifier in CLASSIFIERS:
            frames = {
                rule: load_rows(condition, policy=policy)
                for (d, c, rule), condition in conditions.items()
                if d == dataset and c == classifier
            }
            rows.extend(analyse_coordinate(frames, dataset, classifier))
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    coordinate = pd.DataFrame(rows)
    summary = summarise(coordinate)
    coordinate.to_csv(output / "combination_ablation_unresolved_metrics.csv", index=False)
    summary.to_csv(output / "combination_ablation_unresolved_summary.csv", index=False)
    write_latex(output / "combination_ablation_unresolved.tex", summary)
    # Keep explicit aliases for the terminology used in the analysis note.
    coordinate.to_csv(output / "combination_ablation_initially_unresolved.csv", index=False)
    summary.to_csv(output / "combination_ablation_initially_unresolved_summary.csv", index=False)
    write_latex(output / "combination_ablation_initially_unresolved.tex", summary)
    print(f"Analysed {len(coordinate)} rule-coordinate rows")
    print(f"Wrote unresolved-subset analysis to {output}")


def main() -> int:
    args = parse_args()
    generate_outputs(args.experiment_root, args.spec, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
