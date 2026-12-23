#!/usr/bin/env python3
"""Generate all-method descriptive analyses from completed rule-ablation runs."""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.analysis.generate_combination_ablation_tables import (
    CLASSIFIERS,
    DATASETS,
    RULES,
    load_conditions,
    load_rows,
    metric_row,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_inventory(root: Path, spec_path: Path):
    conditions, provenance = load_conditions(root)
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    policy = str(
        spec.get("data_protocol", {}).get(
            "unseen_test_label_policy", "report_and_score_incorrect"
        )
    )
    frames: dict[tuple[str, str, str], pd.DataFrame] = {}
    rows: list[dict] = []
    for key, condition in conditions.items():
        frame = load_rows(condition, policy=policy)
        frames[key] = frame
        row = metric_row(*key, condition, frame)
        row["correct_count"] = int(frame.loc[frame["scored"], "correct"].sum())
        row["returned_correct_count"] = int(
            frame.loc[frame["scored"] & frame["returned"], "correct"].sum()
        )
        rows.append(row)
    return conditions, frames, pd.DataFrame(rows), provenance


def pairwise_finalacc(inventory: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    indexed = inventory.set_index(["dataset", "classifier", "combiner"])
    for rule_a, rule_b in combinations(RULES, 2):
        coordinate_rows = []
        for dataset in DATASETS:
            for classifier in CLASSIFIERS:
                a = indexed.loc[(dataset, classifier, rule_a)]
                b = indexed.loc[(dataset, classifier, rule_b)]
                delta = float(a.final_accuracy - b.final_accuracy)
                coordinate_rows.append(delta)
        deltas = pd.Series(coordinate_rows)
        records.append(
            {
                "rule_a": rule_a,
                "rule_b": rule_b,
                "coordinates": len(deltas),
                "rule_a_wins": int((deltas > 0).sum()),
                "ties": int((deltas == 0).sum()),
                "rule_b_wins": int((deltas < 0).sum()),
                "mean_delta_a_minus_b_pp": float(deltas.mean() * 100),
                "min_delta_pp": float(deltas.min() * 100),
                "max_delta_pp": float(deltas.max() * 100),
            }
        )
    return pd.DataFrame(records)


def pairwise_accpred(frames: dict[tuple[str, str, str], pd.DataFrame]) -> pd.DataFrame:
    records: list[dict] = []
    for rule_a, rule_b in combinations(RULES, 2):
        for dataset in DATASETS:
            for classifier in CLASSIFIERS:
                left = frames[(dataset, classifier, rule_a)][
                    ["row_id", "scored", "returned", "correct"]
                ].rename(columns={"returned": "returned_a", "correct": "correct_a"})
                right = frames[(dataset, classifier, rule_b)][
                    ["row_id", "scored", "returned", "correct"]
                ].rename(columns={"returned": "returned_b", "correct": "correct_b"})
                merged = left.merge(right, on="row_id", suffixes=("_a", "_b"))
                common = (
                    merged["scored_a"]
                    & merged["scored_b"]
                    & merged["returned_a"]
                    & merged["returned_b"]
                )
                paired = merged.loc[common]
                correct_a = paired["correct_a"].astype(bool)
                correct_b = paired["correct_b"].astype(bool)
                delta = correct_a.astype(int) - correct_b.astype(int)
                records.append(
                    {
                        "dataset": dataset,
                        "classifier": classifier,
                        "rule_a": rule_a,
                        "rule_b": rule_b,
                        "n_both_returned": len(paired),
                        "rule_a_accpred_common": float(correct_a.mean())
                        if len(paired)
                        else None,
                        "rule_b_accpred_common": float(correct_b.mean())
                        if len(paired)
                        else None,
                        "delta_a_minus_b_pp": float(delta.mean() * 100)
                        if len(paired)
                        else None,
                        "rule_a_wins": int((delta > 0).sum()),
                        "ties": int((delta == 0).sum()),
                        "rule_b_wins": int((delta < 0).sum()),
                    }
                )
    return pd.DataFrame(records)


def common_returned_accpred(
    frames: dict[tuple[str, str, str], pd.DataFrame],
) -> pd.DataFrame:
    """Score all rules on one intersection of returned rows."""
    records: list[dict] = []
    for dataset in DATASETS:
        for classifier in CLASSIFIERS:
            coordinate = {
                rule: frames[(dataset, classifier, rule)] for rule in RULES
            }
            reference = coordinate["hcd"]
            merged = reference[
                [
                    "row_id",
                    "true_intent",
                    "scored",
                    "returned",
                    "correct",
                    "predicted_intent",
                    "turns",
                ]
            ].rename(
                columns={
                    "scored": "scored_hcd",
                    "returned": "returned_hcd",
                    "correct": "correct_hcd",
                    "predicted_intent": "predicted_hcd",
                    "turns": "turns_hcd",
                }
            )
            for rule in RULES:
                if rule == "hcd":
                    continue
                current = coordinate[rule][
                    [
                        "row_id",
                        "true_intent",
                        "scored",
                        "returned",
                        "correct",
                        "predicted_intent",
                        "turns",
                    ]
                ].rename(
                    columns={
                        "true_intent": f"true_intent_{rule}",
                        "scored": f"scored_{rule}",
                        "returned": f"returned_{rule}",
                        "correct": f"correct_{rule}",
                        "predicted_intent": f"predicted_{rule}",
                        "turns": f"turns_{rule}",
                    }
                )
                merged = merged.merge(current, on="row_id", validate="one_to_one")
                if not (merged["true_intent"] == merged[f"true_intent_{rule}"]).all():
                    raise ValueError(f"Gold labels differ for {dataset}/{classifier}/{rule}")
                if not merged["scored_hcd"].equals(merged[f"scored_{rule}"]):
                    raise ValueError(f"Scored masks differ for {dataset}/{classifier}/{rule}")

            common = merged["scored_hcd"].copy()
            for rule in RULES:
                common &= merged[f"returned_{rule}"]
            common_rows = merged.loc[common]
            if common_rows.empty:
                raise ValueError(f"No common returned rows for {dataset}/{classifier}")
            predictions = common_rows[[f"predicted_{rule}" for rule in RULES]]
            if predictions.nunique(axis=1, dropna=False).max() != 1:
                raise ValueError(
                    f"Predictions differ on common subset for {dataset}/{classifier}"
                )
            for rule in RULES:
                if (common_rows[f"turns_{rule}"] != 0).any():
                    raise ValueError(
                        f"Clarification turns present on common subset for "
                        f"{dataset}/{classifier}/{rule}"
                    )
                correct = common_rows[f"correct_{rule}"].astype(bool)
                records.append(
                    {
                        "dataset": dataset,
                        "classifier": classifier,
                        "combiner": rule,
                        "n_scored": int(merged["scored_hcd"].sum()),
                        "n_common_returned": int(common.sum()),
                        "common_correct_n": int(correct.sum()),
                        "common_accpred_pct": float(correct.mean() * 100),
                        "common_turns_mean": float(
                            common_rows[f"turns_{rule}"].mean()
                        ),
                    }
                )
    return pd.DataFrame(records)


def summary_table(
    inventory: pd.DataFrame,
    pairwise: pd.DataFrame,
    common_accpred: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []
    for rule in RULES:
        subset = inventory[inventory["combiner"] == rule]
        common_subset = common_accpred[common_accpred["combiner"] == rule]
        opponents = pairwise[(pairwise.rule_a == rule) | (pairwise.rule_b == rule)]
        wins = ties = losses = 0
        for row in opponents.itertuples():
            if row.rule_a == rule:
                wins += row.rule_a_wins
                ties += row.ties
                losses += row.rule_b_wins
            else:
                wins += row.rule_b_wins
                ties += row.ties
                losses += row.rule_a_wins
        best_counts = []
        ranks = []
        for (_, _), coordinate in inventory.groupby(["dataset", "classifier"]):
            values = coordinate.set_index("combiner")["correct_count"]
            best = values.max()
            best_counts.append(int(values[rule] == best))
            ranks.append(float(values.rank(method="average", ascending=False)[rule]))
        rows.append(
            {
                "combiner": rule,
                "coordinates": len(subset),
                "mean_finalacc_pct": float(subset.final_accuracy.mean() * 100),
                "mean_rank_finalacc": float(pd.Series(ranks).mean()),
                "best_or_tied_best_count": int(sum(best_counts)),
                "mean_accpred_pct": float(subset.accuracy_returned.mean() * 100),
                "mean_common_accpred_pct": float(common_subset.common_accpred_pct.mean()),
                "mean_coverage_pct": float(subset.coverage.mean() * 100),
                "mean_abstention_pct": float(subset.abstention_rate.mean() * 100),
                "mean_turns": float(subset.mean_turns.mean()),
                "mean_setcov_pct": float(subset.set_coverage.mean() * 100),
                "mean_candidate_size": float(subset.average_set_size.mean()),
                "all_pair_wins": wins,
                "all_pair_ties": ties,
                "all_pair_losses": losses,
            }
        )
    return pd.DataFrame(rows)


def write_row_ledger(
    path: Path, frames: dict[tuple[str, str, str], pd.DataFrame]
) -> None:
    fields = [
        "dataset",
        "classifier",
        "combiner",
        "seed",
        "row_id",
        "true_intent",
        "predicted_intent",
        "returned",
        "scored",
        "turns",
    ]
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (dataset, classifier, combiner), frame in frames.items():
            for row in frame.itertuples(index=False):
                writer.writerow(
                    {
                        "dataset": dataset,
                        "classifier": classifier,
                        "combiner": combiner,
                        "seed": 42,
                        "row_id": row.row_id,
                        "true_intent": row.true_intent,
                        "predicted_intent": row.predicted_intent,
                        "returned": row.returned,
                        "scored": row.scored,
                        "turns": row.turns,
                    }
                )


def write_latex(output: Path, summary: pd.DataFrame) -> None:
    lines = [
        "% Generated from all 130 completed combination-rule conditions.",
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        "Rule & FinalAcc & Rank & Best/tied & Matched AccPred & Coverage & Abst. & Turns & SetCov & Wins & Ties/Losses \\\\",
        r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        label = str(row.combiner).replace("_", r"\_")
        lines.append(
            f"{label} & {row.mean_finalacc_pct:.2f} & {row.mean_rank_finalacc:.2f} & "
            f"{row.best_or_tied_best_count} & {row.mean_common_accpred_pct:.2f} & "
            f"{row.mean_coverage_pct:.2f} & {row.mean_abstention_pct:.2f} & "
            f"{row.mean_turns:.3f} & {row.mean_setcov_pct:.2f} & "
            f"{row.all_pair_wins} & {row.all_pair_ties}/{row.all_pair_losses} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{All-method descriptive summary across the ten dataset--classifier coordinates. FinalAcc, coverage, abstention, turns and candidate-set quantities are unweighted coordinate means. Matched AccPred is computed for every rule on the single intersection of returned rows across all thirteen rules; this common subset contains 92,942 scored row-coordinate outcomes and has zero clarification turns. Best/tied counts use exact correct-prediction counts within each coordinate. Wins, ties and losses aggregate the 120 descriptive pairwise comparisons for each rule; they are not additional inferential tests.}",
            r"\label{tab:combination_ablation_all_methods}",
            r"\end{table*}",
        ]
    )
    (output / "combination_ablation_all_methods.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def generate_outputs(experiment_root: Path, spec_path: Path, output_dir: Path) -> None:
    conditions, frames, inventory, _provenance = load_inventory(
        experiment_root.resolve(), spec_path.resolve()
    )
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pairwise_final = pairwise_finalacc(inventory)
    pairwise_common = pairwise_accpred(frames)
    common_accpred = common_returned_accpred(frames)
    summary = summary_table(inventory, pairwise_final, common_accpred)
    inventory.to_csv(
        output / "combination_ablation_all_method_coordinate_metrics.csv", index=False
    )
    summary.to_csv(output / "combination_ablation_all_method_summary.csv", index=False)
    pairwise_final.to_csv(
        output / "combination_ablation_finalacc_all_pairs.csv", index=False
    )
    pairwise_final.to_csv(
        output / "combination_ablation_pairwise_deltas.csv", index=False
    )
    pairwise_common.to_csv(
        output / "combination_ablation_accpred_all_pairs.csv", index=False
    )
    common_accpred.to_csv(
        output / "combination_ablation_common_returned_accpred.csv", index=False
    )
    common_accpred.groupby("combiner", as_index=False).agg(
        n_coordinates=("dataset", "size"),
        n_common_returned=("n_common_returned", "sum"),
        common_correct_n=("common_correct_n", "sum"),
        mean_common_accpred_pct=("common_accpred_pct", "mean"),
    ).to_csv(
        output / "combination_ablation_common_returned_accpred_summary.csv",
        index=False,
    )
    summary[["combiner", "all_pair_wins", "all_pair_ties", "all_pair_losses"]].to_csv(
        output / "combination_ablation_pairwise_wtl.csv", index=False
    )
    write_row_ledger(output / "combination_ablation_row_level_compact.csv.gz", frames)
    write_latex(output, summary)
    print(f"Analysed {len(conditions)} conditions")
    print(f"Wrote all-method summary and pairwise descriptive outputs to {output}")


def main() -> int:
    args = parse_args()
    generate_outputs(args.experiment_root, args.spec, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
