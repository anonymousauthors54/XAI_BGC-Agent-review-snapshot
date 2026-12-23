#!/usr/bin/env python3
"""Compare archived simulated-user models under matched HCD conditions.

This is a post-hoc analysis. It does not call an API or rerun BGC. The
historical gpt-4.1-nano traces and the gpt-6-luna HCD traces are paired by
dataset, classifier, seed, and row_id.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

DATASETS = ("banking77", "clinc150", "snips", "atis", "topv2")
CLASSIFIERS = ("logistic", "rbf_svm")
CONDITION = (
    "bgc_k5/hierarchy--hcd--leaf_only--openai_customer_agent--full/predictions.csv"
)
WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)
SPACE_RE = re.compile(r"\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-root", type=Path, required=True)
    parser.add_argument("--luna-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--semantic-embeddings",
        action="store_true",
        help="Add E5 response/query/option cosine metrics (local model only).",
    )
    return parser.parse_args()


def json_value(value: Any, default: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return default


def normalise_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return SPACE_RE.sub(" ", text.strip().lower())


def words(value: Any) -> list[str]:
    return WORD_RE.findall(normalise_text(value))


def first_response(value: Any) -> str:
    responses = json_value(value, [])
    return str(responses[0]) if responses else ""


def first_options(value: Any) -> list[str]:
    options = json_value(value, [])
    if not options:
        return []
    return [str(item) for item in options[0]]


def initial_belief(value: Any) -> dict[str, float]:
    trace = json_value(value, [])
    if not trace:
        return {}
    belief = trace[0].get("belief", {})
    return {str(k): float(v) for k, v in belief.items()}


def terminal_belief(value: Any) -> dict[str, float]:
    trace = json_value(value, [])
    if not trace:
        return {}
    belief = trace[-1].get("belief", {})
    return {str(k): float(v) for k, v in belief.items()}


def last_number(value: Any) -> float:
    values = json_value(value, [])
    if not values:
        return float("nan")
    return float(values[-1])


def vector_l1(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    return float(sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys))


def vector_max_abs(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    return float(
        max(
            (abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys), default=0.0
        )
    )


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    a = np.array([left.get(key, 0.0) for key in keys])
    b = np.array([right.get(key, 0.0) for key in keys])
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 1.0


def option_match(response: str, options: list[str]) -> str:
    reply = normalise_text(response)
    for option in options:
        label = normalise_text(option)
        if label and label in reply:
            return label
    return ""


def token_jaccard(left: str, right: str) -> float:
    left_set = set(words(left))
    right_set = set(words(right))
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def cosine_vectors(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def add_semantic_metrics(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add fixed E5 semantic grounding metrics for jointly triggered rows."""
    from src.models.embeddings import SentenceEmbedder

    mask = pairs["old_first_turn_available"].astype(bool) & pairs[
        "new_first_turn_available"
    ].astype(bool)
    triggered = pairs.loc[mask].copy()
    if triggered.empty:
        return pairs
    texts: list[str] = []
    for row in triggered.itertuples(index=False):
        texts.extend(
            [
                str(row.query),
                str(row.old_response),
                str(row.new_response),
                str(row.old_options_text),
            ]
        )
    unique = list(dict.fromkeys(texts))
    embedder = SentenceEmbedder(model_name="intfloat/e5-base")
    embeddings = embedder.get_embeddings_batch(
        unique, batch_size=256, show_progress=False, prepend_query=False
    )
    lookup = dict(zip(unique, embeddings, strict=True))
    values: dict[str, list[float]] = {
        key: []
        for key in (
            "old_response_query_cos",
            "new_response_query_cos",
            "old_response_option_cos",
            "new_response_option_cos",
            "old_new_response_cos",
        )
    }
    for row in triggered.itertuples(index=False):
        query = lookup[str(row.query)]
        old_response = lookup[str(row.old_response)]
        new_response = lookup[str(row.new_response)]
        options = lookup[str(row.old_options_text)]
        values["old_response_query_cos"].append(cosine_vectors(old_response, query))
        values["new_response_query_cos"].append(cosine_vectors(new_response, query))
        values["old_response_option_cos"].append(cosine_vectors(old_response, options))
        values["new_response_option_cos"].append(cosine_vectors(new_response, options))
        values["old_new_response_cos"].append(
            cosine_vectors(old_response, new_response)
        )
    for key, column_values in values.items():
        pairs.loc[mask, key] = column_values
    for stem in ("response_query_cos", "response_option_cos"):
        pairs.loc[mask, f"delta_{stem}"] = (
            pairs.loc[mask, f"new_{stem}"] - pairs.loc[mask, f"old_{stem}"]
        )
    return pairs


def lexical_metrics(response: str, query: str, options: list[str]) -> dict[str, Any]:
    response_words = words(response)
    query_words = set(words(query))
    option_words = set(words(" ".join(options)))
    response_set = set(response_words)
    return {
        "response_words": len(response_words),
        "response_chars": len(response),
        "response_sentences": len(
            [x for x in re.split(r"[.!?]+", response) if x.strip()]
        ),
        "response_ttr": len(response_set) / len(response_words)
        if response_words
        else 0.0,
        "query_overlap": len(response_set & query_words)
        / len(response_set | query_words)
        if response_set or query_words
        else 0.0,
        "option_overlap": len(response_set & option_words)
        / len(response_set | option_words)
        if response_set or option_words
        else 0.0,
        "question_marker": int("?" in response),
        "negation_marker": int(
            bool(
                re.search(
                    r"\b(no|not|never|cannot|can't|didn't|don't)\b", response.lower()
                )
            )
        ),
        "hedge_marker": int(
            bool(
                re.search(
                    r"\b(maybe|perhaps|probably|think|not sure|might)\b",
                    response.lower(),
                )
            )
        ),
        "fragment": int(bool(response) and not re.search(r"[.!?]$", response.strip())),
    }


def load_pair(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, low_memory=False)
    frame["row_id"] = frame["row_id"].astype(int)
    return frame


def paired_rows(
    historical: pd.DataFrame, luna: pd.DataFrame, dataset: str, classifier: str
) -> pd.DataFrame:
    left = historical.add_suffix("_old").rename(columns={"row_id_old": "row_id"})
    right = luna.add_suffix("_new").rename(columns={"row_id_new": "row_id"})
    merged = left.merge(right, on="row_id", how="inner", validate="one_to_one")
    if len(merged) != len(historical) or len(merged) != len(luna):
        raise ValueError(
            f"row mismatch for {dataset}/{classifier}: {len(historical)} vs {len(luna)} vs {len(merged)}"
        )
    if not (merged["query_old"] == merged["query_new"]).all():
        raise ValueError(f"query mismatch for {dataset}/{classifier}")
    if not (merged["true_intent_old"] == merged["true_intent_new"]).all():
        raise ValueError(f"gold-label mismatch for {dataset}/{classifier}")
    records: list[dict[str, Any]] = []
    for row in merged.itertuples(index=False):
        old_initial = initial_belief(row.belief_trace_old)
        new_initial = initial_belief(row.belief_trace_new)
        old_options = first_options(row.option_sets_old)
        new_options = first_options(row.option_sets_new)
        old_response = first_response(row.responses_old)
        new_response = first_response(row.responses_new)
        old_words = lexical_metrics(old_response, row.query_old, old_options)
        new_words = lexical_metrics(new_response, row.query_new, new_options)
        old_returned = str(row.status_old) == "committed"
        new_returned = str(row.status_new) == "committed"
        old_final = terminal_belief(row.belief_trace_old)
        new_final = terminal_belief(row.belief_trace_new)
        record = {
            "dataset": dataset,
            "classifier": classifier,
            "row_id": int(row.row_id),
            "query": row.query_old,
            "true_intent": row.true_intent_old,
            "old_prediction": row.predicted_intent_old,
            "new_prediction": row.predicted_intent_new,
            "old_correct": int(bool(row.correct_old)),
            "new_correct": int(bool(row.correct_new)),
            "old_returned": int(old_returned),
            "new_returned": int(new_returned),
            "old_turns": float(row.turns_old),
            "new_turns": float(row.turns_new),
            "old_status": row.status_old,
            "new_status": row.status_new,
            "old_seen_in_training": int(bool(row.seen_in_training_old)),
            "new_seen_in_training": int(bool(row.seen_in_training_new)),
            "scored": int(
                bool(row.seen_in_training_old) and bool(row.seen_in_training_new)
            ),
            "old_response": old_response,
            "new_response": new_response,
            "old_response_normalized": normalise_text(old_response),
            "new_response_normalized": normalise_text(new_response),
            "old_options_text": " | ".join(old_options),
            "response_exact_agreement": int(
                normalise_text(old_response) == normalise_text(new_response)
            ),
            "initial_state_max_abs_diff": vector_max_abs(old_initial, new_initial),
            "initial_state_identical": int(
                vector_max_abs(old_initial, new_initial) <= 1e-12
            ),
            "initial_option_content_identical": int(
                set(old_options) == set(new_options)
            ),
            "initial_option_order_identical": int(old_options == new_options),
            "initial_option_count_old": len(old_options),
            "initial_option_count_new": len(new_options),
            "old_response_option_match": option_match(old_response, old_options),
            "new_response_option_match": option_match(new_response, new_options),
            "final_belief_l1": vector_l1(old_final, new_final),
            "final_belief_cosine": cosine(old_final, new_final),
            "old_conflict_final": last_number(row.conflicts_old),
            "new_conflict_final": last_number(row.conflicts_new),
            "old_first_turn_available": int(bool(old_response)),
            "new_first_turn_available": int(bool(new_response)),
            "old_reply_mass_available": 0,
            "new_reply_mass_available": int(bool(json_value(row.reply_masses_new, []))),
            "response_token_jaccard": token_jaccard(old_response, new_response),
            "response_option_match_agreement": int(
                option_match(old_response, old_options)
                == option_match(new_response, new_options)
            ),
        }
        for key, value in old_words.items():
            record[f"old_{key}"] = value
        for key, value in new_words.items():
            record[f"new_{key}"] = value
        for key in old_words:
            record[f"delta_{key}"] = new_words[key] - old_words[key]
        record["delta_correct"] = record["new_correct"] - record["old_correct"]
        record["delta_returned"] = record["new_returned"] - record["old_returned"]
        record["delta_turns"] = record["new_turns"] - record["old_turns"]
        record["delta_conflict_final"] = (
            record["new_conflict_final"] - record["old_conflict_final"]
        )
        old_match = option_match(old_response, old_options)
        new_match = option_match(new_response, new_options)
        if old_match and new_match and old_match == new_match:
            record["option_match_category"] = "both_same_literal_option"
        elif not old_match and not new_match:
            record["option_match_category"] = "both_no_literal_match"
        elif old_match and new_match:
            record["option_match_category"] = "different_literal_options"
        elif old_match:
            record["option_match_category"] = "old_only_literal_match"
        else:
            record["option_match_category"] = "new_only_literal_match"
        records.append(record)
    return pd.DataFrame(records)


def exact_mcnemar(left: pd.Series, right: pd.Series) -> tuple[int, int, float]:
    left = left.astype(int).to_numpy()
    right = right.astype(int).to_numpy()
    b = int(((left == 1) & (right == 0)).sum())
    c = int(((left == 0) & (right == 1)).sum())
    p = float(binomtest(min(b, c), n=b + c, p=0.5).pvalue) if b + c else 1.0
    return b, c, p


def bootstrap_mean(
    values: np.ndarray, rng: np.random.Generator, reps: int
) -> tuple[float, float, float]:
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(values))
    draws = np.empty(reps)
    for start in range(0, reps, 500):
        size = min(500, reps - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        draws[start : start + size] = values[indices].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return point, float(low), float(high)


def paired_permutation_pvalue(
    values: np.ndarray, rng: np.random.Generator, reps: int
) -> float:
    """Two-sided sign-flip p-value for paired continuous differences."""
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    observed = abs(float(np.mean(values)))
    exceed = 0
    for start in range(0, reps, 250):
        size = min(250, reps - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, len(values)))
        null = np.abs((signs * values).mean(axis=1))
        exceed += int((null >= observed).sum())
    return float((exceed + 1) / (reps + 1))


def holm_adjust(p_values: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=p_values.index, dtype=float)
    valid = p_values.dropna().sort_values()
    count = len(valid)
    running = 0.0
    for rank, (index, value) in enumerate(valid.items(), start=1):
        running = max(running, min(1.0, float(value) * (count - rank + 1)))
        result.loc[index] = running
    return result


def _decision_summary(frame: pd.DataFrame) -> dict[str, float]:
    """Return the six compact decision outcomes on the scored rows."""
    scored = frame[frame["scored"].astype(bool)]
    if scored.empty:
        return {
            key: float("nan")
            for key in (
                "finalacc_old",
                "finalacc_new",
                "accpred_old",
                "accpred_new",
                "coverage_old",
                "coverage_new",
                "abstention_old",
                "abstention_new",
                "turns_old",
                "turns_new",
                "prediction_agreement",
            )
        }
    old_returned = scored["old_returned"].astype(bool)
    new_returned = scored["new_returned"].astype(bool)
    return {
        "finalacc_old": float(scored["old_correct"].mean()),
        "finalacc_new": float(scored["new_correct"].mean()),
        "accpred_old": float(scored.loc[old_returned, "old_correct"].mean()),
        "accpred_new": float(scored.loc[new_returned, "new_correct"].mean()),
        "coverage_old": float(old_returned.mean()),
        "coverage_new": float(new_returned.mean()),
        "abstention_old": float((~old_returned).mean()),
        "abstention_new": float((~new_returned).mean()),
        "turns_old": float(scored["old_turns"].mean()),
        "turns_new": float(scored["new_turns"].mean()),
        "prediction_agreement": float(
            (
                scored["old_prediction"].fillna("")
                == scored["new_prediction"].fillna("")
            ).mean()
        ),
    }


def compact_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the single three-panel table used by the manuscript."""
    triggered = frame[
        frame["old_first_turn_available"].astype(bool)
        & frame["new_first_turn_available"].astype(bool)
    ]
    scored = frame[frame["scored"].astype(bool)]
    decision = _decision_summary(frame)
    rows = [
        {
            "panel": "Response",
            "metric": "Response words",
            "population": f"{len(triggered):,} jointly triggered",
            "old": triggered["old_response_words"].mean(),
            "new": triggered["new_response_words"].mean(),
            "delta_or_agreement": (
                triggered["new_response_words"].mean()
                - triggered["old_response_words"].mean()
            ),
        },
        {
            "panel": "Response",
            "metric": "Response TTR",
            "population": f"{len(triggered):,} jointly triggered",
            "old": triggered["old_response_ttr"].mean(),
            "new": triggered["new_response_ttr"].mean(),
            "delta_or_agreement": (
                triggered["new_response_ttr"].mean()
                - triggered["old_response_ttr"].mean()
            ),
        },
        {
            "panel": "Response",
            "metric": "Exact response agreement",
            "population": f"{len(triggered):,} jointly triggered",
            "old": np.nan,
            "new": np.nan,
            "delta_or_agreement": triggered["response_exact_agreement"].mean(),
        },
        {
            "panel": "Response",
            "metric": "Literal option-match agreement",
            "population": f"{len(triggered):,} jointly triggered",
            "old": np.nan,
            "new": np.nan,
            "delta_or_agreement": triggered["response_option_match_agreement"].mean(),
        },
        {
            "panel": "Response",
            "metric": "Reply--query cosine",
            "population": f"{len(triggered):,} jointly triggered",
            "old": triggered["old_response_query_cos"].mean(),
            "new": triggered["new_response_query_cos"].mean(),
            "delta_or_agreement": (
                triggered["new_response_query_cos"].mean()
                - triggered["old_response_query_cos"].mean()
            ),
        },
        {
            "panel": "Response",
            "metric": "Reply--option cosine",
            "population": f"{len(triggered):,} jointly triggered",
            "old": triggered["old_response_option_cos"].mean(),
            "new": triggered["new_response_option_cos"].mean(),
            "delta_or_agreement": (
                triggered["new_response_option_cos"].mean()
                - triggered["old_response_option_cos"].mean()
            ),
        },
        {
            "panel": "Response",
            "metric": "Cross-model reply cosine",
            "population": f"{len(triggered):,} jointly triggered",
            "old": np.nan,
            "new": np.nan,
            "delta_or_agreement": triggered["old_new_response_cos"].mean(),
        },
        {
            "panel": "Evidence",
            "metric": "L1 distance: all rows",
            "population": f"{len(frame):,} matched rows",
            "old": np.nan,
            "new": np.nan,
            "delta_or_agreement": frame["final_belief_l1"].mean(),
        },
        {
            "panel": "Evidence",
            "metric": "L1 distance: jointly triggered",
            "population": f"{len(triggered):,} jointly triggered",
            "old": np.nan,
            "new": np.nan,
            "delta_or_agreement": triggered["final_belief_l1"].mean(),
        },
        {
            "panel": "Evidence",
            "metric": "Final conflict",
            "population": f"{len(triggered):,} jointly triggered",
            "old": triggered["old_conflict_final"].mean(),
            "new": triggered["new_conflict_final"].mean(),
            "delta_or_agreement": (
                triggered["new_conflict_final"].mean()
                - triggered["old_conflict_final"].mean()
            ),
        },
        {
            "panel": "Decision",
            "metric": "FinalAcc",
            "population": f"{len(scored):,} scored rows",
            "old": decision["finalacc_old"],
            "new": decision["finalacc_new"],
            "delta_or_agreement": decision["finalacc_new"] - decision["finalacc_old"],
        },
        {
            "panel": "Decision",
            "metric": "AccPred",
            "population": (
                f"{int(scored['old_returned'].sum()):,} / "
                f"{int(scored['new_returned'].sum()):,} returned scored"
            ),
            "old": decision["accpred_old"],
            "new": decision["accpred_new"],
            "delta_or_agreement": decision["accpred_new"] - decision["accpred_old"],
        },
        {
            "panel": "Decision",
            "metric": "Coverage",
            "population": f"{len(scored):,} scored rows",
            "old": decision["coverage_old"],
            "new": decision["coverage_new"],
            "delta_or_agreement": decision["coverage_new"] - decision["coverage_old"],
        },
        {
            "panel": "Decision",
            "metric": "Abstention",
            "population": f"{len(scored):,} scored rows",
            "old": decision["abstention_old"],
            "new": decision["abstention_new"],
            "delta_or_agreement": (
                decision["abstention_new"] - decision["abstention_old"]
            ),
        },
        {
            "panel": "Decision",
            "metric": "Mean turns",
            "population": f"{len(scored):,} scored rows",
            "old": decision["turns_old"],
            "new": decision["turns_new"],
            "delta_or_agreement": decision["turns_new"] - decision["turns_old"],
        },
        {
            "panel": "Decision",
            "metric": "Final prediction agreement",
            "population": f"{len(scored):,} scored rows",
            "old": np.nan,
            "new": np.nan,
            "delta_or_agreement": decision["prediction_agreement"],
        },
    ]
    return pd.DataFrame(rows)


def write_compact_latex(summary: pd.DataFrame, path: Path) -> None:
    """Write the compact three-panel table without adding inferential claims."""

    def fmt(value: Any, metric: str, agreement: bool = False) -> str:
        if pd.isna(value):
            return "--"
        if agreement or metric in {
            "FinalAcc",
            "AccPred",
            "Coverage",
            "Abstention",
            "Exact response agreement",
            "Literal option-match agreement",
            "Final prediction agreement",
        }:
            return f"{float(value) * 100:.2f}\\%"
        if metric == "Response words":
            return f"{float(value):.2f}"
        if metric == "Response TTR":
            return f"{float(value):.3f}"
        if metric in {"Reply--query cosine", "Reply--option cosine"}:
            return f"{float(value):.3f}"
        if metric == "Mean turns":
            return f"{float(value):.4f}"
        return f"{float(value):.4f}"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"Panel & Metric & Population & \texttt{gpt-4.1-nano} & \texttt{gpt-6-luna} & $\Delta$ / agreement \\",
        r"\midrule",
    ]
    previous_panel = None
    for row in summary.itertuples(index=False):
        if previous_panel is not None and row.panel != previous_panel:
            lines.append(r"\addlinespace")
        agreement = row.metric in {
            "Exact response agreement",
            "Literal option-match agreement",
            "Final prediction agreement",
        }
        delta = fmt(row.delta_or_agreement, row.metric, agreement=agreement)
        if row.metric in {"FinalAcc", "AccPred", "Coverage", "Abstention"}:
            delta = f"{float(row.delta_or_agreement) * 100:+.2f}\\,pp"
        elif row.metric in {
            "Cross-model reply cosine",
            "L1 distance: all rows",
            "L1 distance: jointly triggered",
        }:
            delta = f"{float(row.delta_or_agreement):.4f}"
        elif row.metric not in {
            "Exact response agreement",
            "Literal option-match agreement",
            "Final prediction agreement",
        }:
            delta = f"{float(row.delta_or_agreement):+.4f}"
        lines.append(
            f"{row.panel} & {row.metric} & {row.population} & "
            f"{fmt(row.old, row.metric)} & {fmt(row.new, row.metric)} & {delta} \\\\"
        )
        previous_panel = row.panel
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Matched simulated-user model sensitivity under the canonical BGC $K=5$ HCD configuration. Values are row-weighted pooled summaries. Response metrics use 4,271 rows where both models produced a first clarification response. Decision metrics use 97,178 scored rows; the AccPred denominators are 96,877 and 96,937 returned rows for the historical and Luna models. The all-rows L1 distance uses all 97,316 matched rows. Literal option-match agreement includes joint non-matches and is not semantic agreement.}",
            r"\label{tab:simulated_user_sensitivity}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def statistical_summary(pairs: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    metrics = {
        "correct": ("old_correct", "new_correct", "binary_scored"),
        "returned": ("old_returned", "new_returned", "binary_scored"),
        "turns": ("old_turns", "new_turns", "continuous_scored"),
        "response_words": (
            "old_response_words",
            "new_response_words",
            "continuous_triggered",
        ),
        "response_chars": (
            "old_response_chars",
            "new_response_chars",
            "continuous_triggered",
        ),
        "response_ttr": (
            "old_response_ttr",
            "new_response_ttr",
            "continuous_triggered",
        ),
        "final_belief_l1_all": (None, None, "derived_all"),
        "final_belief_l1_triggered": (None, None, "derived_triggered"),
        "final_conflict": (
            "old_conflict_final",
            "new_conflict_final",
            "continuous_triggered",
        ),
    }
    rows: list[dict[str, Any]] = []
    coordinate_groups = list(pairs.groupby(["dataset", "classifier"], sort=True))
    for coordinate, frame in coordinate_groups:
        rows.extend(_summary_for_group(coordinate, frame, metrics, reps, rng))
    rows.extend(_summary_for_group(("pooled", "all"), pairs, metrics, reps, rng))
    result = pd.DataFrame(rows)
    pooled = result["dataset"].eq("pooled")
    result.loc[pooled, "p_value"] = np.nan
    result["family"] = result["metric"].map(
        {
            "correct": "decision",
            "returned": "decision",
            "turns": "decision",
            "response_words": "response",
            "response_chars": "response",
            "response_ttr": "response",
            "final_belief_l1_all": "evidence",
            "final_belief_l1_triggered": "evidence",
            "final_conflict": "evidence",
        }
    )
    result["p_holm"] = np.nan
    for indices in result.loc[~pooled].groupby("family").groups.values():
        result.loc[indices, "p_holm"] = holm_adjust(result.loc[indices, "p_value"])
    return result


def _summary_for_group(
    coordinate: Any,
    frame: pd.DataFrame,
    metrics: dict[str, tuple],
    reps: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    dataset, classifier = coordinate
    rows: list[dict[str, Any]] = []
    triggered = frame[
        frame["old_first_turn_available"].astype(bool)
        & frame["new_first_turn_available"].astype(bool)
    ]
    scored = frame[frame["scored"].astype(bool)]
    for metric, (old_col, new_col, kind) in metrics.items():
        if kind == "derived_all":
            values = frame["final_belief_l1"].to_numpy(dtype=float)
        elif kind == "derived_triggered":
            values = triggered["final_belief_l1"].to_numpy(dtype=float)
        if kind in {"derived_all", "derived_triggered"}:
            point, low, high = bootstrap_mean(values, rng, reps)
            rows.append(
                {
                    "dataset": dataset,
                    "classifier": classifier,
                    "metric": metric,
                    "n": len(values),
                    "old_mean": 0.0,
                    "new_mean": point,
                    "delta": point,
                    "ci_low": low,
                    "ci_high": high,
                    "mcnemar_b": "",
                    "mcnemar_c": "",
                    "p_value": np.nan,
                }
            )
            continue
        if kind.endswith("scored"):
            subset = scored
        elif kind.endswith("triggered"):
            subset = triggered
        else:
            subset = frame
        left = subset[old_col].to_numpy(dtype=float)
        right = subset[new_col].to_numpy(dtype=float)
        delta = right - left
        point, low, high = bootstrap_mean(delta, rng, reps)
        b = c = ""
        p_value: Any = ""
        if kind == "binary_scored":
            b, c, p_value = exact_mcnemar(subset[old_col], subset[new_col])
        else:
            p_value = paired_permutation_pvalue(delta, rng, reps)
        rows.append(
            {
                "dataset": dataset,
                "classifier": classifier,
                "metric": metric,
                "n": len(subset),
                "old_mean": float(np.mean(left)) if len(left) else float("nan"),
                "new_mean": float(np.mean(right)) if len(right) else float("nan"),
                "delta": point,
                "ci_low": low,
                "ci_high": high,
                "mcnemar_b": b,
                "mcnemar_c": c,
                "p_value": p_value,
            }
        )
    return rows


def add_report_pvalue_columns(stats: pd.DataFrame) -> pd.DataFrame:
    """Represent permutation floors as bounds in the release CSV."""
    result = stats.copy()

    def p_value_text(value: Any) -> str:
        if pd.isna(value):
            return ""
        return "<=1e-4" if float(value) <= 1e-4 else f"{float(value):.4f}"

    def holm_text(value: Any, raw_p: Any) -> str:
        if pd.isna(value) or pd.isna(raw_p):
            return ""
        # The largest predefined Holm family contains 30 tests; the
        # 10,000-permutation floor is therefore bounded by 30/10,001.
        if float(raw_p) <= 1e-4:
            return "<=0.003"
        return f"{float(value):.4f}"

    result["p_value_display"] = result["p_value"].map(p_value_text)
    result["p_holm_display"] = [
        holm_text(value, raw_p)
        for value, raw_p in zip(result["p_holm"], result["p_value"], strict=True)
    ]
    return result


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_pairs: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for classifier in CLASSIFIERS:
            old_path = (
                args.historical_root / dataset / classifier / "seed-00042" / CONDITION
            )
            new_path = args.luna_root / dataset / classifier / "seed-00042" / CONDITION
            old = load_pair(old_path)
            new = load_pair(new_path)
            pair = paired_rows(old, new, dataset, classifier)
            all_pairs.append(pair)
            triggered = pair[
                pair["old_first_turn_available"].astype(bool)
                & pair["new_first_turn_available"].astype(bool)
            ]
            scored = pair[pair["scored"].astype(bool)]
            scored_triggered = triggered[triggered["scored"].astype(bool)]
            audit_rows.append(
                {
                    "dataset": dataset,
                    "classifier": classifier,
                    "rows": len(pair),
                    "scored_rows": int(pair["scored"].sum()),
                    "triggered_both": len(triggered),
                    "scored_triggered_both": len(scored_triggered),
                    "initial_state_identical_pct": float(
                        pair["initial_state_identical"].mean() * 100
                    ),
                    "initial_option_content_identical_pct": float(
                        pair["initial_option_content_identical"].mean() * 100
                    ),
                    "initial_option_order_identical_pct": float(
                        pair["initial_option_order_identical"].mean() * 100
                    ),
                    "question_text_available": False,
                    "response_exact_agreement_pct_triggered": float(
                        triggered["response_exact_agreement"].mean() * 100
                    )
                    if len(triggered)
                    else float("nan"),
                    "response_token_jaccard_mean_triggered": float(
                        triggered["response_token_jaccard"].mean()
                    )
                    if len(triggered)
                    else float("nan"),
                    "response_option_match_agreement_pct_triggered": float(
                        triggered["response_option_match_agreement"].mean() * 100
                    )
                    if len(triggered)
                    else float("nan"),
                    **{
                        f"option_match_{category}_n": int(
                            (triggered["option_match_category"] == category).sum()
                        )
                        for category in (
                            "both_same_literal_option",
                            "both_no_literal_match",
                            "different_literal_options",
                            "old_only_literal_match",
                            "new_only_literal_match",
                        )
                    },
                    "final_prediction_agreement_pct": float(
                        (
                            scored["old_prediction"].fillna("")
                            == scored["new_prediction"].fillna("")
                        ).mean()
                        * 100
                    ),
                    "status_agreement_pct": float(
                        (
                            scored["old_status"].fillna("")
                            == scored["new_status"].fillna("")
                        ).mean()
                        * 100
                    ),
                    "prediction_changed_n": int(
                        (
                            scored["old_prediction"].fillna("")
                            != scored["new_prediction"].fillna("")
                        ).sum()
                    ),
                    "status_changed_n": int(
                        (
                            scored["old_status"].fillna("")
                            != scored["new_status"].fillna("")
                        ).sum()
                    ),
                }
            )
    pairs = pd.concat(all_pairs, ignore_index=True)
    if args.semantic_embeddings:
        pairs = add_semantic_metrics(pairs)
    pairs.to_csv(
        args.output_dir / "matched_response_evidence_decisions.csv", index=False
    )
    pd.DataFrame(audit_rows).to_csv(args.output_dir / "pairing_audit.csv", index=False)
    stats = statistical_summary(pairs, args.bootstrap_reps, args.seed)
    stats = add_report_pvalue_columns(stats)
    stats.to_csv(args.output_dir / "statistical_tests.csv", index=False)
    summary = pd.DataFrame(audit_rows)
    summary.to_csv(args.output_dir / "coordinate_summary.csv", index=False)
    compact = compact_summary(pairs)
    compact.to_csv(
        args.output_dir / "simulated_user_sensitivity_compact.csv", index=False
    )
    write_compact_latex(
        compact, args.output_dir / "simulated_user_sensitivity_compact.tex"
    )
    print(f"matched rows: {len(pairs):,}")
    print(
        f"triggered rows: {int((pairs['old_first_turn_available'] & pairs['new_first_turn_available']).sum()):,}"
    )
    print(f"output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
