#!/usr/bin/env python3
"""Generate verified tables for the 13-rule BGC combination ablation."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


RULES = (
    "hcd",
    "flat_dempster",
    "hier_dempster",
    "lca",
    "discounted_dempster",
    "pcr5",
    "linear_pool",
    "replace_reply",
    "no_update",
    "yager",
    "dubois_prade",
    "smets",
    "murphy",
)
DATASETS = ("banking77", "clinc150", "snips", "atis", "topv2")
CLASSIFIERS = ("logistic", "rbf_svm")
CONDITION_RE = re.compile(
    r"hierarchy--(?P<rule>.+)--leaf_only--openai_customer_agent--full$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=Path("outputs/combination_reruns/xai_bgc_combination_ablation_rerun_001"),
    )
    parser.add_argument("--spec", type=Path, default=Path("config/experiments/combination_rules_rerun.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/ablation"))
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def as_bool(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    mapping = {"true": True, "false": False, "1": True, "0": False}
    converted = values.astype(str).str.strip().str.lower().map(mapping)
    if converted.isna().any():
        raise ValueError(f"Cannot parse boolean values: {values[converted.isna()].unique()}")
    return converted.astype(bool)


def bootstrap_bounds(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    """Return a paired bootstrap interval without materialising a large matrix.

    FinalAcc and matched-returned AccPred are binary outcomes. For these
    outcomes, the paired differences are in {-1, 0, 1}; sampling their three
    category counts with a multinomial draw is exactly the same nonparametric
    paired bootstrap as resampling rows, but keeps TOPv2 runs tractable.
    """
    delta = np.asarray(values_a, dtype=float) - np.asarray(values_b, dtype=float)
    if not np.isin(delta, (-1.0, 0.0, 1.0)).all():
        from src.experiments.statistics import paired_bootstrap_difference

        result = paired_bootstrap_difference(
            values_a,
            values_b,
            n_bootstrap=n_bootstrap,
            confidence_level=0.95,
            seed=seed,
        )
        return result.lower, result.upper
    counts = np.array([(delta == -1.0).sum(), (delta == 0.0).sum(), (delta == 1.0).sum()])
    probabilities = counts / len(delta)
    draws = np.random.default_rng(seed).multinomial(len(delta), probabilities, size=n_bootstrap)
    bootstrap_means = (draws[:, 2] - draws[:, 0]) / len(delta)
    lower, upper = np.quantile(bootstrap_means, (0.025, 0.975))
    return float(lower), float(upper)


def load_conditions(root: Path) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    conditions: dict[tuple[str, str, str], dict[str, Any]] = {}
    digests: set[tuple[str, str | None]] = set()
    for dataset in DATASETS:
        for classifier in CLASSIFIERS:
            base = root / dataset / classifier / "seed-00042" / "bgc_k5"
            if not base.is_dir():
                raise FileNotFoundError(f"Missing coordinate directory: {base}")
            for run_dir in sorted(base.glob("*--full")):
                match = CONDITION_RE.fullmatch(run_dir.name)
                if not match:
                    continue
                rule = match.group("rule")
                if rule not in RULES:
                    raise ValueError(f"Unexpected rule in {run_dir}: {rule}")
                key = (dataset, classifier, rule)
                if key in conditions:
                    raise ValueError(f"Duplicate condition: {key}")
                required = ("manifest.json", "run_summary.json", "metrics.json", "predictions.csv")
                missing = [name for name in required if not (run_dir / name).is_file()]
                if missing:
                    raise FileNotFoundError(f"{run_dir} missing {missing}")
                manifest = read_json(run_dir / "manifest.json")
                summary = read_json(run_dir / "run_summary.json")
                if summary.get("status") != "complete":
                    raise ValueError(f"Condition is not complete: {run_dir}")
                identity = manifest.get("identity", {})
                if identity.get("dataset") != dataset or identity.get("classifier") != classifier:
                    raise ValueError(f"Manifest identity mismatch: {run_dir}")
                digests.add((str(manifest.get("spec_sha256")), manifest.get("source_sha256")))
                conditions[key] = {
                    "path": run_dir,
                    "manifest": manifest,
                    "metrics": read_json(run_dir / "metrics.json"),
                }
    expected = {(d, c, r) for d in DATASETS for c in CLASSIFIERS for r in RULES}
    missing = sorted(expected.difference(conditions))
    if missing:
        raise ValueError(f"Missing {len(missing)} conditions; first entries: {missing[:5]}")
    if len(digests) != 1:
        raise ValueError(f"Conditions do not share one spec/source digest pair: {sorted(digests)}")
    return conditions, {"spec_sha256": next(iter(digests))[0], "source_sha256": next(iter(digests))[1]}


def load_rows(condition: dict[str, Any], *, policy: str) -> pd.DataFrame:
    path = condition["path"] / "predictions.csv"
    header = pd.read_csv(path, nrows=0).columns
    required = {"row_id", "true_intent", "predicted_intent", "correct", "turns"}
    if policy == "exclude_clinc_oos":
        required.add("seen_in_training")
    missing = required.difference(header)
    if missing:
        raise ValueError(f"{path} missing fields: {sorted(missing)}")
    frame = pd.read_csv(path, usecols=sorted(required))
    if frame.empty or frame["row_id"].duplicated().any():
        raise ValueError(f"Invalid row set in {path}")
    frame["correct"] = as_bool(frame["correct"])
    frame["returned"] = frame["predicted_intent"].notna() & frame["predicted_intent"].astype(str).str.strip().ne("")
    if policy == "exclude_clinc_oos":
        frame["scored"] = as_bool(frame["seen_in_training"])
    else:
        frame["scored"] = True
    return frame.sort_values("row_id").reset_index(drop=True)


def metric_row(dataset: str, classifier: str, rule: str, condition: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    scored = frame[frame["scored"]].copy()
    returned = scored["returned"].to_numpy(dtype=bool)
    correct = scored["correct"].to_numpy(dtype=bool)
    metrics = condition["metrics"]
    return {
        "dataset": dataset,
        "classifier": classifier,
        "seed": 42,
        "combiner": rule,
        "condition": condition["path"].name,
        "n_full": len(frame),
        "n_scored": len(scored),
        "unseen_excluded_n": int((~frame["scored"]).sum()),
        "returned_n": int(returned.sum()),
        "abstained_n": int((~returned).sum()),
        "final_accuracy": float(correct.mean()),
        "accuracy_returned": float(correct[returned].mean()) if returned.any() else np.nan,
        "coverage": float(returned.mean()),
        "abstention_rate": float((~returned).mean()),
        "mean_turns": float(scored["turns"].mean()),
        "set_coverage": metrics.get("set_coverage"),
        "average_set_size": metrics.get("average_set_size"),
        "singleton_rate": metrics.get("singleton_rate"),
        "clarification_rate": metrics.get("clarification_rate"),
        "total_conflict_rate": metrics.get("total_conflict_rate"),
        "llm_calls": metrics.get("llm_calls"),
        "response_cache_hits": metrics.get("response_cache_hits"),
        "input_tokens": metrics.get("input_tokens"),
        "output_tokens": metrics.get("output_tokens"),
        "total_seconds": metrics.get("total_seconds"),
    }


def paired_comparisons(
    conditions: dict[tuple[str, str, str], dict[str, Any]],
    frames: dict[tuple[str, str, str], pd.DataFrame],
    *,
    bootstrap_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.experiments.statistics import holm_bonferroni, mcnemar_exact

    final_rows: list[dict[str, Any]] = []
    accpred_rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for classifier in CLASSIFIERS:
            reference = frames[(dataset, classifier, "hcd")]
            for rule_index, rule in enumerate(RULES):
                if rule == "hcd":
                    continue
                candidate = frames[(dataset, classifier, rule)]
                merged = candidate.merge(
                    reference,
                    on="row_id",
                    suffixes=("_rule", "_hcd"),
                    validate="one_to_one",
                )
                if not (merged["true_intent_rule"] == merged["true_intent_hcd"]).all():
                    raise ValueError(f"Gold labels differ for {dataset}/{classifier}/{rule}")
                scored = merged["scored_rule"] & merged["scored_hcd"]
                if not scored.all() and scored.sum() != merged["scored_rule"].sum():
                    raise ValueError("Unseen-label masks differ between paired conditions")
                paired = merged[scored].copy()
                rule_correct = paired["correct_rule"].to_numpy(dtype=bool)
                hcd_correct = paired["correct_hcd"].to_numpy(dtype=bool)
                bootstrap_lower, bootstrap_upper = bootstrap_bounds(
                    rule_correct,
                    hcd_correct,
                    n_bootstrap=bootstrap_samples,
                    seed=42 + rule_index,
                )
                test = mcnemar_exact(rule_correct, hcd_correct)
                final_rows.append({
                    "dataset": dataset,
                    "classifier": classifier,
                    "seed": 42,
                    "combiner": rule,
                    "reference": "hcd",
                    "n_full": len(merged),
                    "n_scored": len(paired),
                    "rule_finalacc": float(rule_correct.mean()),
                    "hcd_finalacc": float(hcd_correct.mean()),
                    "hcd_minus_rule_pp": float((hcd_correct.mean() - rule_correct.mean()) * 100),
                    "ci_lower_pp": float(-bootstrap_upper * 100),
                    "ci_upper_pp": float(-bootstrap_lower * 100),
                    "rule_only_correct": test.a_only_correct,
                    "hcd_only_correct": test.b_only_correct,
                    "discordant": test.discordant,
                    "mcnemar_p": test.p_value,
                })
                common = paired["returned_rule"] & paired["returned_hcd"]
                if not common.any():
                    raise ValueError(f"No common returned rows for {dataset}/{classifier}/{rule}")
                rule_common = paired.loc[common, "correct_rule"].to_numpy(dtype=bool)
                hcd_common = paired.loc[common, "correct_hcd"].to_numpy(dtype=bool)
                bootstrap_lower, bootstrap_upper = bootstrap_bounds(
                    rule_common,
                    hcd_common,
                    n_bootstrap=bootstrap_samples,
                    seed=10_042 + rule_index,
                )
                test = mcnemar_exact(rule_common, hcd_common)
                accpred_rows.append({
                    "dataset": dataset,
                    "classifier": classifier,
                    "seed": 42,
                    "combiner": rule,
                    "reference": "hcd",
                    "n_full_pairs": len(merged),
                    "n_both_returned": int(common.sum()),
                    "rule_accpred_common": float(rule_common.mean()),
                    "hcd_accpred_common": float(hcd_common.mean()),
                    "hcd_minus_rule_pp": float((hcd_common.mean() - rule_common.mean()) * 100),
                    "ci_lower_pp": float(-bootstrap_upper * 100),
                    "ci_upper_pp": float(-bootstrap_lower * 100),
                    "rule_only_correct": test.a_only_correct,
                    "hcd_only_correct": test.b_only_correct,
                    "discordant": test.discordant,
                    "mcnemar_p": test.p_value,
                })
    final_p = holm_bonferroni(final_rows[i]["mcnemar_p"] for i in range(len(final_rows)))
    accpred_p = holm_bonferroni(accpred_rows[i]["mcnemar_p"] for i in range(len(accpred_rows)))
    for row, adjusted in zip(final_rows, final_p):
        row["mcnemar_p_holm"] = adjusted
    for row, adjusted in zip(accpred_rows, accpred_p):
        row["mcnemar_p_holm"] = adjusted
    return pd.DataFrame(final_rows), pd.DataFrame(accpred_rows)


def latex_number(value: Any, digits: int = 2) -> str:
    if pd.isna(value):
        return "--"
    return f"{float(value):.{digits}f}"


def latex_p(value: Any) -> str:
    if pd.isna(value):
        return "--"
    value = float(value)
    return f"{value:.2g}" if value < 0.001 else f"{value:.3f}"


def latex_rule(value: Any) -> str:
    """Escape rule identifiers for use in a LaTeX table."""
    return str(value).replace("_", r"\_")


def write_latex_tables(
    output: Path,
    inventory: pd.DataFrame,
    final: pd.DataFrame,
    accpred: pd.DataFrame,
) -> None:
    classifier_label = {"logistic": "Log.", "rbf_svm": "SVM"}
    lines = [
        "% Generated from the completed 13-rule combination ablation.",
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Rule & Dataset & Clf. & $N_s$ & HCD FinalAcc & Rule FinalAcc & $\Delta$ (pp) & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for rule in RULES:
        if rule == "hcd":
            continue
        subset = final[final["combiner"] == rule].sort_values(["dataset", "classifier"])
        for _, row in subset.iterrows():
            lines.append(
                f"{latex_rule(rule)} & {row.dataset} & {classifier_label[row.classifier]} & "
                f"{int(row.n_scored):,} & {latex_number(row.hcd_finalacc * 100)} & "
                f"{latex_number(row.rule_finalacc * 100)} & {latex_number(row.hcd_minus_rule_pp, 2)} & "
                f"{latex_p(row.mcnemar_p_holm)} \\\\" 
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Combination-rule ablation against canonical HCD under the fixed archived BGC thresholds. $N_s$ is the scored denominator after the declared unseen-label policy. $\Delta$ is HCD minus the alternative rule in FinalAcc percentage points. Exact two-sided McNemar p-values are Holm-adjusted across the 120 FinalAcc comparisons (12 rules $\times$ 10 dataset--classifier coordinates).}",
        r"\label{tab:combination_ablation_finalacc}",
        r"\end{table*}",
    ])
    (output / "combination_ablation_finalacc.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "% Generated from the completed 13-rule combination ablation.",
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Rule & Dataset & Clf. & $N_{\mathrm{both}}$ & HCD AccPred & Rule AccPred & $\Delta$ (pp) & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for rule in RULES:
        if rule == "hcd":
            continue
        subset = accpred[accpred["combiner"] == rule].sort_values(["dataset", "classifier"])
        for _, row in subset.iterrows():
            lines.append(
                f"{latex_rule(rule)} & {row.dataset} & {classifier_label[row.classifier]} & "
                f"{int(row.n_both_returned):,} & {latex_number(row.hcd_accpred_common * 100)} & "
                f"{latex_number(row.rule_accpred_common * 100)} & {latex_number(row.hcd_minus_rule_pp, 2)} & "
                f"{latex_p(row.mcnemar_p_holm)} \\\\" 
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Matched-returned AccPred companion to Table~\ref{tab:combination_ablation_finalacc}. Each row uses only queries on which HCD and the alternative both returned an intent. $\Delta$ is HCD minus the alternative in percentage points. Exact two-sided McNemar p-values are Holm-adjusted across the separate 120-comparison AccPred family.}",
        r"\label{tab:combination_ablation_accpred}",
        r"\end{table*}",
    ])
    (output / "combination_ablation_accpred.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = final.groupby("combiner", sort=False).agg(
        coordinates=("dataset", "size"),
        mean_hcd_finalacc=("hcd_finalacc", "mean"),
        mean_rule_finalacc=("rule_finalacc", "mean"),
        mean_delta_pp=("hcd_minus_rule_pp", "mean"),
        significant=("mcnemar_p_holm", lambda s: int((s < 0.05).sum())),
    ).reset_index()
    lines = [
        "% Generated from the completed 13-rule combination ablation.",
        r"\begin{table}[H]\centering\small",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule Rule & Coordinates & Mean HCD FinalAcc & Mean rule FinalAcc & Mean $\Delta$ (pp) \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{latex_rule(row.combiner)} & {int(row.coordinates)} & "
            f"{latex_number(row.mean_hcd_finalacc * 100)} & {latex_number(row.mean_rule_finalacc * 100)} & "
            f"{latex_number(row.mean_delta_pp)} \\\\" 
        )
    lines += [
        r"\bottomrule\end{tabular}",
        r"\caption{Descriptive rule-level summary across the ten dataset--classifier coordinates. Means are unweighted across coordinates and are not pooled across test examples.}",
        r"\label{tab:combination_ablation_rule_summary}",
        r"\end{table}",
    ]
    (output / "combination_ablation_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (output / "combination_ablation_tables.tex").write_text(
        "% Generated table bundle; include individual files when table placement is required.\n"
        "\\input{combination_ablation_finalacc}\n"
        "\\input{combination_ablation_accpred}\n"
        "\\input{combination_ablation_summary}\n"
        "\\input{combination_ablation_all_methods}\n"
        "\\input{combination_ablation_unresolved}\n"
        "\\input{combination_ablation_finalacc_pairwise_heatmap}\n",
        encoding="utf-8",
    )


def write_readme(output: Path, *, provenance: dict[str, Any], n_conditions: int) -> None:
    text = f"""# Combination-rule ablation analysis

This package is generated from {n_conditions} completed K=5 conditions in
`outputs/combination_reruns/xai_bgc_combination_ablation_rerun_001`.

- 13 rules, five datasets, two classifiers, seed 42.
- Canonical reference: `hcd`.
- Simulated user: `gpt-6-luna` for every ablation condition.
- Archived BGC thresholds are fixed across rules.
- A rule can change belief-ranked options and later simulated replies; these
  are complete-system mechanism outcomes, not frozen-reply counterfactuals.
- Full-split FinalAcc and matched-returned AccPred use separate 120-comparison
  Holm families (12 alternatives x 10 dataset--classifier coordinates).
- The all-method table uses Matched AccPred on the intersection of returned
  rows across all 13 rules; this common subset has 92,942 row-coordinate
  outcomes and identical predictions for every rule.
- Unseen-label exclusions follow the experiment specification and are reported
  through both `n_full` and `n_scored`.

The historical main benchmark used `gpt-4.1-nano`; its results are not mixed
with this ablation. The simulated-user model reproducibility/sensitivity study
is a separate robustness analysis and is not generated by this package.

The common-returned files are
`combination_ablation_common_returned_accpred.csv` and
`combination_ablation_common_returned_accpred_summary.csv`.

Provenance: `spec_sha256={provenance['spec_sha256']}`,
`source_sha256={provenance['source_sha256']}`.
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = args.experiment_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    policy = str(spec["data_protocol"].get("unseen_test_label_policy", "report_and_score_incorrect"))
    if policy not in {"report_and_score_incorrect", "exclude_clinc_oos"}:
        raise ValueError(f"Unsupported unseen-label policy: {policy}")
    conditions, provenance = load_conditions(root)
    frames: dict[tuple[str, str, str], pd.DataFrame] = {}
    inventory_rows: list[dict[str, Any]] = []
    for key, condition in conditions.items():
        dataset, classifier, rule = key
        frame = load_rows(condition, policy=policy)
        frames[key] = frame
        inventory_rows.append(metric_row(dataset, classifier, rule, condition, frame))
    inventory = pd.DataFrame(inventory_rows).sort_values(["dataset", "classifier", "combiner"])
    final, accpred = paired_comparisons(conditions, frames, bootstrap_samples=args.bootstrap_samples)
    outcomes = inventory[inventory["combiner"] != "hcd"].copy()
    hcd = inventory[inventory["combiner"] == "hcd"].set_index(["dataset", "classifier"])
    outcomes["hcd_final_accuracy"] = [hcd.loc[(r.dataset, r.classifier), "final_accuracy"] for r in outcomes.itertuples()]
    outcomes["hcd_coverage"] = [hcd.loc[(r.dataset, r.classifier), "coverage"] for r in outcomes.itertuples()]
    outcomes["hcd_mean_turns"] = [hcd.loc[(r.dataset, r.classifier), "mean_turns"] for r in outcomes.itertuples()]
    outcomes["delta_finalacc_pp"] = (outcomes["hcd_final_accuracy"] - outcomes["final_accuracy"]) * 100
    outcomes["delta_coverage_pp"] = (outcomes["hcd_coverage"] - outcomes["coverage"]) * 100
    outcomes["delta_turns"] = outcomes["hcd_mean_turns"] - outcomes["mean_turns"]
    inventory.to_csv(output / "combination_ablation_metrics.csv", index=False)
    outcomes.to_csv(output / "combination_ablation_outcomes.csv", index=False)
    final.to_csv(output / "combination_ablation_finalacc_significance.csv", index=False)
    accpred.to_csv(output / "combination_ablation_accpred_significance.csv", index=False)
    pd.concat([
        final.assign(outcome="FinalAcc"),
        accpred.assign(outcome="AccPred"),
    ], ignore_index=True, sort=False).to_csv(output / "combination_ablation_significance.csv", index=False)
    write_latex_tables(output, inventory, final, accpred)
    write_readme(output, provenance=provenance, n_conditions=len(conditions))
    from scripts.analysis.generate_combination_ablation_descriptive import (
        generate_outputs as generate_descriptive_outputs,
    )
    from scripts.analysis.generate_combination_ablation_unresolved_analysis import (
        generate_outputs as generate_unresolved_outputs,
    )

    generate_descriptive_outputs(root, args.spec, output)
    generate_unresolved_outputs(root, args.spec, output)
    print(f"Validated {len(conditions)} conditions")
    print(f"Output: {output}")
    print(f"FinalAcc Holm family: {len(final)} comparisons")
    print(f"AccPred Holm family: {len(accpred)} comparisons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
