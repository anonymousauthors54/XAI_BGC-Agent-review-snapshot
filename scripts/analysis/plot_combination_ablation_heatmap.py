#!/usr/bin/env python3
"""Plot the all-method mean FinalAcc pairwise-difference heatmap."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairwise-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pairwise = pd.read_csv(args.pairwise_csv)
    matrix = pd.DataFrame(0.0, index=RULES, columns=RULES)
    for row in pairwise.itertuples(index=False):
        value = float(row.mean_delta_a_minus_b_pp)
        matrix.loc[row.rule_a, row.rule_b] = value
        matrix.loc[row.rule_b, row.rule_a] = -value

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(
        output / "combination_ablation_finalacc_pairwise_mean_delta_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    limit = max(0.1, float(np.abs(matrix.to_numpy()).max()))
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit)
    labels = [rule.replace("_", " ") for rule in RULES]
    ax.set_xticks(range(len(RULES)), labels=labels, rotation=55, ha="right")
    ax.set_yticks(range(len(RULES)), labels=labels)
    ax.set_xlabel("Column rule")
    ax.set_ylabel("Row rule")
    ax.set_title(
        "Mean FinalAcc difference across ten dataset--classifier coordinates (row minus column, pp)"
    )
    for i in range(len(RULES)):
        for j in range(len(RULES)):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.78)
    colorbar.set_label("FinalAcc difference (percentage points)")
    fig.tight_layout()
    fig.savefig(
        output / "combination_ablation_finalacc_pairwise_heatmap.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        output / "combination_ablation_finalacc_pairwise_heatmap.png",
        dpi=240,
        bbox_inches="tight",
    )
    plt.close(fig)

    (output / "combination_ablation_finalacc_pairwise_heatmap.tex").write_text(
        "\\begin{figure*}[t]\n"
        "\\centering\n"
        "\\includegraphics[width=0.92\\textwidth]{combination_ablation_finalacc_pairwise_heatmap.pdf}\n"
        "\\caption{All-method descriptive pairwise comparison. Each cell reports the mean FinalAcc difference in percentage points between the row and column rules across the ten dataset--classifier coordinates. Positive values favour the row rule. This is descriptive and does not add a new inferential testing family.}\n"
        "\\label{fig:combination_ablation_pairwise_heatmap}\n"
        "\\end{figure*}\n",
        encoding="utf-8",
    )
    print(f"Wrote heatmap outputs to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
