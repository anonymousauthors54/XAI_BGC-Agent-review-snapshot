"""Query selector for identifying problematic samples for user study."""

import json
import logging
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class QuerySelector:
    """Select problematic queries for user study based on model performance."""

    def __init__(
        self,
        min_interactions: int = 2,
        max_confidence: float = 0.7,
        problematic_ratio: float = 0.5,
    ):
        """Initialize query selector.

        Args:
            min_interactions: Minimum clarification turns to consider
            max_confidence: Maximum confidence for low-confidence queries
            problematic_ratio: Fraction of samples allocated to problematic queries
        """
        self.min_interactions = min_interactions
        self.max_confidence = max_confidence
        self.problematic_ratio = min(max(problematic_ratio, 0.0), 1.0)

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add computed columns: num_interactions, is_correct.

        IMPORTANT: is_correct validates predictions against GROUND TRUTH labels,
        not confidence scores. Model can be confidently wrong!
        """
        df = df.copy()

        # Count interactions
        if "interaction" in df.columns:
            df["num_interactions"] = df["interaction"].apply(
                lambda x: x.count("Chatbot:") if pd.notna(x) else 0
            )
        elif "num_interactions" not in df.columns:
            df["num_interactions"] = 0

        # Check correctness: Compare prediction to ground truth label
        # NOTE: High confidence ≠ correct! We validate against true_intent.
        df["is_correct"] = df["true_intent"] == df["predicted_intent"]

        return df

    def select_by_interaction_levels(
        self, results_df: pd.DataFrame, max_samples: int
    ) -> pd.DataFrame:
        """Select queries by success and interaction level.

        Categories are based on GROUND TRUTH CORRECTNESS (not confidence):
        - successful_level1: CORRECT predictions (true_intent == predicted_intent) with exactly 2 turns
        - successful_level2: CORRECT predictions with >2 turns
        - problematic_level1: INCORRECT predictions with exactly 2 turns
        - problematic_level2: INCORRECT predictions with >2 turns

        NOTE: Model can have high confidence but be wrong! We validate against
        dataset labels to identify actual successes vs failures.
        """
        df = self._preprocess(results_df)

        # Filter high-interaction only
        df = df[df["num_interactions"] >= self.min_interactions].copy()
        logger.info(f"Filtered to {len(df)} high-interaction queries")

        # Split by level and correctness
        categories = {
            "successful_level1": df[(df["is_correct"]) & (df["num_interactions"] == 2)],
            "successful_level2": df[(df["is_correct"]) & (df["num_interactions"] > 2)],
            "problematic_level1": df[
                (~df["is_correct"]) & (df["num_interactions"] == 2)
            ],
            "problematic_level2": df[
                (~df["is_correct"]) & (df["num_interactions"] > 2)
            ],
        }

        # Remove empty categories
        categories = {k: v for k, v in categories.items() if len(v) > 0}

        if not categories:
            logger.warning("No queries found!")
            return pd.DataFrame()

        # Log availability
        for cat, cat_df in categories.items():
            logger.info(f"{cat}: {len(cat_df)} available")

        # Balanced sampling
        per_cat = max_samples // len(categories)
        remainder = max_samples % len(categories)

        selected = []
        for idx, (cat, cat_df) in enumerate(categories.items()):
            n = per_cat + (1 if idx < remainder else 0)
            n = min(n, len(cat_df))
            sample = cat_df.sample(n=n, random_state=42).copy()
            sample["selection_category"] = cat
            selected.append(sample)
            logger.info(f"{cat}: selected {n}")

        result = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
        logger.info(f"Total: {len(result)} queries")
        return result

    def select_worst_queries(
        self, results_df: pd.DataFrame, max_samples: int
    ) -> pd.DataFrame:
        """Select most problematic queries."""
        df = self._preprocess(results_df)

        # Prioritize: high interaction + incorrect + low confidence
        problematic = df[
            (df["num_interactions"] >= self.min_interactions) & (~df["is_correct"])
        ]

        if len(problematic) == 0:
            # Fallback to incorrect only
            problematic = df[~df["is_correct"]]

        if len(problematic) == 0:
            # Fallback to low confidence
            problematic = df[df["confidence"] <= self.max_confidence]

        # Sort by interactions (desc) then confidence (asc)
        problematic = problematic.sort_values(
            by=["num_interactions", "confidence"], ascending=[False, True]
        )

        selected = problematic.head(max_samples).copy()
        selected["selection_category"] = "worst"
        logger.info(f"Selected {len(selected)} worst queries")
        return selected

    def select_high_interaction(
        self, results_df: pd.DataFrame, max_samples: int
    ) -> pd.DataFrame:
        """Mix of problematic and successful high-interaction queries."""
        df = self._preprocess(results_df)

        # Filter high-interaction
        df = df[df["num_interactions"] >= self.min_interactions]

        problematic = df[~df["is_correct"]].sort_values(
            by=["num_interactions", "confidence"], ascending=[False, True]
        )
        successful = df[df["is_correct"]].sort_values(
            by=["num_interactions", "confidence"], ascending=[False, False]
        )

        # Allocate samples
        n_prob = round(max_samples * self.problematic_ratio)
        n_succ = max_samples - n_prob

        prob_sample = problematic.head(n_prob).copy()
        succ_sample = successful.head(n_succ).copy()

        # Handle shortfalls
        if len(prob_sample) < n_prob and len(successful) > n_succ:
            extra = successful.iloc[n_succ : n_succ + (n_prob - len(prob_sample))]
            succ_sample = pd.concat([succ_sample, extra], ignore_index=True)

        if len(succ_sample) < n_succ and len(problematic) > n_prob:
            extra = problematic.iloc[n_prob : n_prob + (n_succ - len(succ_sample))]
            prob_sample = pd.concat([prob_sample, extra], ignore_index=True)

        # Label and combine
        if len(prob_sample) > 0:
            prob_sample["selection_category"] = "problematic"
        if len(succ_sample) > 0:
            succ_sample["selection_category"] = "successful"

        selected = pd.concat(
            [df for df in [prob_sample, succ_sample] if len(df) > 0], ignore_index=True
        )

        logger.info(f"Selected {len(selected)} high-interaction queries")
        return selected

    def select_for_user_study(
        self,
        results_df: pd.DataFrame,
        max_samples: int = 100,
        strategy: str = "interaction_levels",
    ) -> pd.DataFrame:
        """Select specific queries for user study.

        Args:
            results_df: DataFrame with evaluation results
            max_samples: Maximum number of queries to select
            strategy: Selection strategy:
                - 'interaction_levels': Split by success and level (default)
                - 'worst': Most problematic queries
                - 'high_interaction': Mix of problematic and successful

        Returns:
            DataFrame with selected queries
        """
        if strategy == "interaction_levels":
            selected = self.select_by_interaction_levels(results_df, max_samples)
        elif strategy == "worst":
            selected = self.select_worst_queries(results_df, max_samples)
        elif strategy == "high_interaction":
            selected = self.select_high_interaction(results_df, max_samples)
        else:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                f"Valid options: 'interaction_levels', 'worst', 'high_interaction'"
            )

        logger.info(f"Selected {len(selected)} queries using '{strategy}' strategy")
        return selected

    def generate_study_summary(self, selected_df: pd.DataFrame) -> dict:
        """Generate summary statistics."""
        if selected_df.empty:
            return {
                "total_selected": 0,
                "avg_interactions": 0.0,
                "avg_confidence": 0.0,
                "accuracy": 0.0,
                "categories": {},
            }

        return {
            "total_selected": len(selected_df),
            "avg_interactions": float(selected_df["num_interactions"].mean()),
            "avg_confidence": float(selected_df["confidence"].mean()),
            "accuracy": float(selected_df["is_correct"].mean()),
            "categories": selected_df["selection_category"].value_counts().to_dict(),
            "intent_distribution": (
                selected_df["true_intent"].value_counts().head(10).to_dict()
                if "true_intent" in selected_df.columns
                else {}
            ),
        }


class V4TroublesomeQuerySelector:
    """Aggregate configured full model arms and select hard queries reproducibly.

    Selection happens once per unique dataset ``row_id`` after all configured
    model, classifier, and seed runs. Humans therefore see queries, not
    duplicated model conditions. The output is an intentionally difficult
    evaluation subset and must not be described as representative of the full
    test distribution.
    """

    def __init__(
        self,
        *,
        min_clarification_rate: float = 0.5,
        max_mean_confidence: float = 0.7,
        high_conflict: float = 0.5,
    ) -> None:
        for name, value in (
            ("min_clarification_rate", min_clarification_rate),
            ("max_mean_confidence", max_mean_confidence),
            ("high_conflict", high_conflict),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        self.min_clarification_rate = min_clarification_rate
        self.max_mean_confidence = max_mean_confidence
        self.high_conflict = high_conflict

    def aggregate_dataset(
        self,
        dataset: str,
        runs: Sequence[tuple[str, pd.DataFrame]],
    ) -> pd.DataFrame:
        """Return one diagnostic row per full-test query for one dataset."""
        if not runs:
            raise ValueError(f"No full model runs supplied for {dataset}")
        required = {
            "row_id",
            "query",
            "true_intent",
            "predicted_intent",
            "correct",
        }
        reference_ids: set[int] | None = None
        frames: list[pd.DataFrame] = []
        for run_name, source in runs:
            missing = sorted(required.difference(source.columns))
            if missing:
                raise ValueError(f"{run_name} is missing columns: {missing}")
            frame = source.copy()
            if frame["row_id"].duplicated().any():
                raise ValueError(f"{run_name} contains duplicate row_id values")
            ids = set(frame["row_id"].astype(int))
            if reference_ids is None:
                reference_ids = ids
            elif ids != reference_ids:
                raise ValueError(f"{run_name} does not align with other {dataset} runs")
            frame["run_name"] = run_name
            if "confidence" not in frame:
                frame["confidence"] = np.nan
            if "turns" not in frame:
                frame["turns"] = 0
            frame["unresolved"] = self._unresolved(frame)
            frame["asked"] = (
                self._boolean_series(frame["asked"], "asked")
                if "asked" in frame
                else frame["turns"].astype(float) > 0
            )
            frame["correct"] = self._boolean_series(frame["correct"], "correct")
            frame["max_conflict"] = frame.apply(self._max_conflict, axis=1)
            frames.append(frame)

        combined = pd.concat(frames, ignore_index=True)
        rows: list[dict[str, object]] = []
        for row_id, group in combined.groupby("row_id", sort=True):
            query_values = group["query"].astype(str).unique()
            truth_values = group["true_intent"].astype(str).unique()
            if len(query_values) != 1 or len(truth_values) != 1:
                raise ValueError(
                    f"row_id {row_id} has inconsistent query or truth across runs"
                )
            predictions = group["predicted_intent"].dropna().astype(str)
            n_predictions = int(predictions.nunique())
            n_runs = len(group)
            error_rate = 1.0 - float(group["correct"].astype(bool).mean())
            unresolved_rate = float(group["unresolved"].astype(bool).mean())
            clarification_rate = float(group["asked"].astype(bool).mean())
            mean_turns = float(group["turns"].astype(float).mean())
            confidence_values = pd.to_numeric(
                group["confidence"], errors="coerce"
            ).dropna()
            mean_confidence = (
                float(confidence_values.mean()) if len(confidence_values) else 0.0
            )
            max_conflict = float(group["max_conflict"].max())
            disagreement_rate = (
                0.0 if n_runs <= 1 else (n_predictions - 1) / (n_runs - 1)
            )
            reasons = self._reasons(
                error_rate=error_rate,
                unresolved_rate=unresolved_rate,
                clarification_rate=clarification_rate,
                mean_confidence=mean_confidence,
                max_conflict=max_conflict,
                prediction_count=n_predictions,
            )
            score = (
                4.0 * unresolved_rate
                + 3.0 * error_rate
                + 2.0 * disagreement_rate
                + 1.5 * clarification_rate
                + 0.25 * mean_turns
                + (1.0 - mean_confidence)
                + 0.5 * max_conflict
            )
            rows.append(
                {
                    "dataset": dataset,
                    "row_id": int(row_id),
                    "query": query_values[0],
                    "true_intent": truth_values[0],
                    "n_model_runs": n_runs,
                    "error_rate": error_rate,
                    "unresolved_rate": unresolved_rate,
                    "clarification_rate": clarification_rate,
                    "mean_turns": mean_turns,
                    "mean_confidence": mean_confidence,
                    "max_conflict": max_conflict,
                    "prediction_count": n_predictions,
                    "trouble_reasons": json.dumps(reasons),
                    "trouble_score": score,
                    "is_troublesome": bool(reasons),
                }
            )
        return pd.DataFrame(rows).sort_values(
            ["trouble_score", "row_id"],
            ascending=[False, True],
            ignore_index=True,
        )

    def select_all_datasets(
        self,
        dataset_runs: Mapping[str, Sequence[tuple[str, pd.DataFrame]]],
        *,
        queries_per_dataset: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Select an equal deterministic troublesome-query quota per dataset."""
        if queries_per_dataset <= 0:
            raise ValueError("queries_per_dataset must be positive")
        diagnostics: list[pd.DataFrame] = []
        selected: list[pd.DataFrame] = []
        for dataset in sorted(dataset_runs):
            frame = self.aggregate_dataset(dataset, dataset_runs[dataset])
            hard = frame[frame["is_troublesome"]].head(queries_per_dataset).copy()
            hard["selection_rank"] = np.arange(1, len(hard) + 1)
            diagnostics.append(frame)
            selected.append(hard)
        return (
            pd.concat(selected, ignore_index=True),
            pd.concat(diagnostics, ignore_index=True),
        )

    @staticmethod
    def _unresolved(frame: pd.DataFrame) -> pd.Series:
        prediction_missing = frame["predicted_intent"].isna() | (
            frame["predicted_intent"].astype(str).str.strip() == ""
        )
        if "status" not in frame:
            return prediction_missing
        return prediction_missing | (frame["status"].astype(str) != "committed")

    @staticmethod
    def _max_conflict(row: pd.Series) -> float:
        value = row.get("conflicts", "[]")
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = []
        if not isinstance(value, (list, tuple)):
            value = []
        values = [float(item) for item in value]
        total_conflict = row.get("total_conflict", False)
        if isinstance(total_conflict, str):
            total_conflict = total_conflict.strip().lower() == "true"
        if bool(total_conflict):
            values.append(1.0)
        return max(values, default=0.0)

    @staticmethod
    def _boolean_series(series: pd.Series, field_name: str) -> pd.Series:
        if pd.api.types.is_bool_dtype(series):
            return series.astype(bool)
        normalized = series.astype(str).str.strip().str.lower()
        allowed = {"true", "false", "1", "0"}
        invalid = sorted(set(normalized).difference(allowed))
        if invalid:
            raise ValueError(f"{field_name} contains non-boolean values: {invalid}")
        return normalized.isin({"true", "1"})

    def _reasons(
        self,
        *,
        error_rate: float,
        unresolved_rate: float,
        clarification_rate: float,
        mean_confidence: float,
        max_conflict: float,
        prediction_count: int,
    ) -> list[str]:
        reasons: list[str] = []
        if unresolved_rate > 0.0:
            reasons.append("unresolved")
        if error_rate >= 0.5:
            reasons.append("majority_incorrect")
        if prediction_count > 1:
            reasons.append("prediction_disagreement")
        if clarification_rate >= self.min_clarification_rate:
            reasons.append("frequent_clarification")
        if mean_confidence <= self.max_mean_confidence:
            reasons.append("low_confidence")
        if max_conflict >= self.high_conflict:
            reasons.append("high_conflict")
        return reasons
