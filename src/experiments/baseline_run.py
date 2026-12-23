"""Versioned execution of B2 selective and B3/B4 set baselines."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.openai_runtime import chat_request_identity

from .artifacts import ArtifactStore, RunIdentity
from .baselines import (
    candidate_set_metrics,
    coverage_matched_threshold,
    lac_calibration_quantile,
    lac_prediction_sets,
    select_alpha_by_accuracy,
    selective_predictions,
    top_k_prediction_sets,
)
from .evidence import BackboneEvidence, load_backbone_evidence
from .intent_inventory import load_leaf_intent_descriptions
from .metrics import classification_metrics
from .progress import ProgressReporter
from .responders import (
    CachedDirectIntentResponder,
    CachedOpenAIResponder,
    FirstOptionResponder,
    take_events,
)
from .spec import ExperimentSpec


class ReplyMapper:
    """Map a free-text reply to a displayed option with explicit fallback."""

    def __init__(
        self,
        evidence: BackboneEvidence,
        embedder_factory: Callable[[], Any],
    ) -> None:
        self.evidence = evidence
        self._embedder_factory = embedder_factory
        self._embedder = None

    def map(self, response: str, options: Sequence[str]) -> tuple[str | None, str]:
        normalised_response = self._normalise(response)
        exact = [
            option
            for option in options
            if self._normalise(option) == normalised_response
        ]
        if len(exact) == 1:
            return exact[0], "exact"
        contained = [
            option
            for option in options
            if self._normalise(option) in normalised_response
        ]
        if len(contained) == 1:
            return contained[0], "contained_label"
        if self._embedder is None:
            self._embedder = self._embedder_factory()
        embedding = self._embedder.get_embedding(response)
        probabilities = self.evidence.classifier.predict_proba(
            embedding.reshape(1, -1)
        )[0]
        predicted = self.evidence.classes[int(np.argmax(probabilities))]
        if predicted in options:
            return predicted, "classifier_reply_map"
        return None, "unmappable"

    @staticmethod
    def _normalise(value: str) -> str:
        return " ".join(str(value).lower().replace("_", " ").split())


class BaselineExperiment:
    """Evaluate B2, B3, or B4 from one immutable shared B1 artifact."""

    def __init__(
        self,
        *,
        project_root: str | Path,
        spec: ExperimentSpec,
        dataset: str,
        classifier_type: str,
        seed: int,
        method: str,
        smoke: bool,
        use_openai: bool,
        direct_classifier_model: str | None = None,
        alpha: float | None = None,
        target_coverage: float | None = None,
        evidence: BackboneEvidence | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.spec = spec
        self.dataset = dataset
        self.classifier_type = classifier_type
        self.seed = seed
        self.method = method.lower()
        self.smoke = smoke
        self.use_openai = use_openai
        self.direct_classifier_model = direct_classifier_model
        self.alpha = alpha
        self.target_coverage = target_coverage
        self._evidence = evidence
        self._validate()

    def run(self, *, resume: bool = False) -> Path:
        if resume:
            existing = self._existing_complete_run()
            if existing is not None:
                return existing
        evidence = self._evidence or load_backbone_evidence(
            project_root=self.project_root,
            spec=self.spec,
            dataset=self.dataset,
            classifier_type=self.classifier_type,
            seed=self.seed,
            smoke=self.smoke,
        )
        probabilities = evidence.test_probabilities()
        truth = evidence.predictions["true_intent"].astype(str).tolist()
        if self.method == "b2":
            return self._run_b2(evidence, probabilities, truth, resume=resume)
        if self.method in {"b5", "b5_top3"}:
            return self._run_b5(evidence, truth, resume=resume)
        return self._run_interactive(
            evidence,
            probabilities,
            truth,
            resume=resume,
        )

    def _existing_complete_run(self) -> Path | None:
        """Find a completed target before loading evidence or calling an LLM."""
        store = ArtifactStore(self.project_root, self.spec)
        mode = self._mode
        responder_name = (
            CachedOpenAIResponder.name if self.use_openai else FirstOptionResponder.name
        )
        condition: str | None = None
        if self.method == "b2":
            if self.target_coverage is None:
                return None
            condition = f"coverage-{float(self.target_coverage):.4f}--{mode}"
        elif self.method == "b3":
            top_k = int(self.spec.raw["baselines"]["b3_top_k"])
            condition = f"top-{top_k}--{responder_name}--{mode}"
        elif self.method == "b4":
            if self.alpha is None:
                return None
            condition = f"alpha-{float(self.alpha):.4f}--{responder_name}--{mode}"
        elif self.method in {"b5", "b5_top3"}:
            model = self.direct_classifier_model or str(
                self.spec.raw["llm"]["direct_classifier_model"]
            )
            suffix = "top3" if self.method == "b5_top3" else "single"
            condition = f"direct-{suffix}-{model}--{mode}"

        if condition is not None:
            identity = RunIdentity(
                self.dataset,
                self.classifier_type,
                self.seed,
                self.method,
                condition,
            )
            run_dir = store.run_dir(identity)
            if (run_dir / "run_summary.json").is_file():
                store.assert_resume_compatible(run_dir)
                return run_dir
            return None

        # B4-selected chooses alpha from calibration data, so locate its
        # already-persisted selected-alpha condition without running the sweep.
        method_root = store.run_dir(
            RunIdentity(self.dataset, self.classifier_type, self.seed, self.method, "")
        )
        matches = tuple(
            path
            for path in method_root.glob(f"selected-alpha-*--{responder_name}--{mode}")
            if (path / "run_summary.json").is_file()
        )
        if len(matches) != 1:
            return None
        store.assert_resume_compatible(matches[0])
        return matches[0]

    def _run_b2(
        self,
        evidence: BackboneEvidence,
        probabilities: np.ndarray,
        truth: list[str],
        *,
        resume: bool,
    ) -> Path:
        calibration_probabilities = evidence.calibration_probabilities()
        threshold = coverage_matched_threshold(
            calibration_probabilities.max(axis=1),
            target_coverage=float(self.target_coverage),
        )
        predictions = selective_predictions(
            probabilities,
            evidence.classes,
            threshold=threshold,
        )
        candidate_sets = tuple(
            (value,) if value is not None else () for value in predictions
        )
        metrics = classification_metrics(
            truth,
            predictions,
            training_labels=evidence.classes,
            unseen_test_label_policy=str(
                self.spec.raw["data_protocol"].get(
                    "unseen_test_label_policy", "report_and_score_incorrect"
                )
            ),
            report_seen_class_accuracy=bool(
                self.spec.raw["data_protocol"].get("report_seen_class_accuracy", True)
            ),
        )
        metrics.update(candidate_set_metrics(truth, candidate_sets))
        metrics.update(
            {
                "target_coverage": float(self.target_coverage),
                "calibrated_maxprob_threshold": threshold,
                "mean_turns": 0.0,
                "clarification_rate": 0.0,
            }
        )
        frame = evidence.predictions[["row_id", "query", "true_intent"]].copy()
        frame["predicted_intent"] = predictions
        frame["correct"] = [left == right for left, right in zip(predictions, truth)]
        frame["candidate_set"] = [json.dumps(values) for values in candidate_sets]
        frame["set_contains_oracle"] = [
            label in values for label, values in zip(truth, candidate_sets)
        ]
        frame["set_size"] = [len(values) for values in candidate_sets]
        condition = f"coverage-{float(self.target_coverage):.4f}--{self._mode}"
        return self._persist(
            evidence,
            frame,
            metrics,
            condition=condition,
            resume=resume,
            run_metadata={
                "target_coverage": self.target_coverage,
                "threshold": threshold,
            },
        )

    def _run_b5(
        self,
        evidence: BackboneEvidence,
        truth: list[str],
        *,
        resume: bool,
    ) -> Path:
        llm = self.spec.raw["llm"]
        cache_root = Path(str(llm["response_cache"]))
        if not cache_root.is_absolute():
            cache_root = self.project_root / cache_root
        model = self.direct_classifier_model or str(llm["direct_classifier_model"])
        descriptions = load_leaf_intent_descriptions(
            self.project_root,
            self.dataset,
            evidence.classes,
        )
        is_top3 = self.method == "b5_top3"
        responder = CachedDirectIntentResponder(
            cache_root=cache_root / "direct_intent",
            model=model,
            temperature=float(llm.get("direct_classifier_temperature", 0.0)),
            max_tokens=int(llm.get("direct_classifier_max_output_tokens", 32)),
            label_descriptions=descriptions,
            output_mode="top_k" if is_top3 else "single",
            top_k=3,
            max_retries=int(llm["max_retries"]),
            timeout_seconds=float(llm["request_timeout_seconds"]),
        )
        rows: list[dict[str, Any]] = []
        progress = ProgressReporter(
            label=(f"B5 {self.dataset}/{self.classifier_type}/seed-{self.seed:05d}"),
            total=len(evidence.predictions),
        )
        for row_number, (_, source) in enumerate(evidence.predictions.iterrows()):
            if self.smoke and not self.use_openai:
                raw_response = (
                    json.dumps(
                        {
                            "labels": [
                                str(source["predicted_intent"]),
                                *[
                                    label
                                    for label in evidence.classes
                                    if label != str(source["predicted_intent"])
                                ][:2],
                            ]
                        }
                    )
                    if is_top3
                    else str(source["predicted_intent"])
                )
                event = None
            else:
                raw_response = responder(str(source["query"]), evidence.classes)
                event = responder.events[-1]
            if is_top3:
                candidate_set = parse_ranked_labels(raw_response, evidence.classes, k=3)
                prediction = candidate_set[0] if candidate_set else None
            else:
                candidate_set = (map_label_response(raw_response, evidence.classes),)
                prediction = candidate_set[0]
                candidate_set = () if prediction is None else candidate_set
            fallback = prediction is None
            # An unmappable direct-LLM label is an incorrect B5 outcome. Do
            # not silently replace it with the trained classifier's argmax:
            # that would turn B5 into a hybrid baseline and make the result
            # incomparable with the documented zero-shot protocol.
            label = truth[row_number]
            rows.append(
                {
                    "row_id": int(source["row_id"]),
                    "query": str(source["query"]),
                    "true_intent": label,
                    "predicted_intent": prediction,
                    "correct": prediction == label,
                    "raw_response": raw_response,
                    "candidate_set": json.dumps(candidate_set),
                    "set_contains_oracle": label in candidate_set,
                    "set_size": len(candidate_set),
                    "fallback_reason": "unmappable_reply" if fallback else None,
                    "llm_calls": int(event is not None and not event.cache_hit),
                    "response_cache_hits": int(event is not None and event.cache_hit),
                    "input_tokens": event.input_tokens if event else 0,
                    "output_tokens": event.output_tokens if event else 0,
                    "latency_ms": event.latency_ms if event else 0.0,
                }
            )
            progress.update(
                row_number + 1,
                api_calls=sum(
                    not response_event.cache_hit
                    for response_event in (event,)
                    if response_event is not None
                ),
                cache_hits=sum(
                    response_event.cache_hit
                    for response_event in (event,)
                    if response_event is not None
                ),
                force=row_number + 1 == len(evidence.predictions),
            )
            take_events(responder)
        frame = pd.DataFrame(rows)
        metrics = classification_metrics(
            truth,
            frame["predicted_intent"].tolist(),
            training_labels=evidence.classes,
            unseen_test_label_policy=str(
                self.spec.raw["data_protocol"].get(
                    "unseen_test_label_policy", "report_and_score_incorrect"
                )
            ),
            report_seen_class_accuracy=bool(
                self.spec.raw["data_protocol"].get("report_seen_class_accuracy", True)
            ),
        )
        metrics.update(
            {
                "mean_turns": 0.0,
                "clarification_rate": 0.0,
                "unmappable_fallback_rate": float(
                    frame["fallback_reason"].notna().mean()
                ),
                "llm_calls": int(frame["llm_calls"].sum()),
                "response_cache_hits": int(frame["response_cache_hits"].sum()),
                "input_tokens": int(frame["input_tokens"].sum()),
                "output_tokens": int(frame["output_tokens"].sum()),
                "mean_latency_ms": float(frame["latency_ms"].mean()),
                **candidate_set_metrics(truth, frame["candidate_set"].map(json.loads)),
            }
        )
        suffix = "top3" if is_top3 else "single"
        condition = f"direct-{suffix}-{responder.model}--{self._mode}"
        return self._persist(
            evidence,
            frame,
            metrics,
            condition=condition,
            resume=resume,
            run_metadata={
                "model": responder.model,
                "output_mode": "top_k" if is_top3 else "single",
                "top_k": 3 if is_top3 else 1,
                "label_inventory_source": (
                    f"config/hierarchies/{self.dataset}_intents.json"
                ),
                "prompt_protocol": "direct-intent-v3-described",
                "model_source": (
                    "cli_override"
                    if self.direct_classifier_model is not None
                    else "spec"
                ),
                "mapping_fallback": "unmappable_reply_scores_incorrect",
            },
        )

    def _run_interactive(
        self,
        evidence: BackboneEvidence,
        probabilities: np.ndarray,
        truth: list[str],
        *,
        resume: bool,
    ) -> Path:
        descriptions = load_leaf_intent_descriptions(
            self.project_root, self.dataset, evidence.classes
        )
        responder = self._response_provider(descriptions)
        mapper = ReplyMapper(evidence, self._embedder_factory(evidence))
        selection_metadata: dict[str, Any] = {}
        effective_alpha = self.alpha
        if self.method == "b4_selected":
            effective_alpha, selection_metadata = self._select_b4_alpha(
                evidence,
                responder,
                mapper,
            )

        if self.method == "b3":
            candidate_sets = top_k_prediction_sets(
                probabilities,
                evidence.classes,
                k=int(self.spec.raw["baselines"]["b3_top_k"]),
            )
            method_condition = f"top-{self.spec.raw['baselines']['b3_top_k']}"
        else:
            calibration_quantile = lac_calibration_quantile(
                evidence.calibration_probabilities(),
                evidence.classes,
                evidence.calibration_labels,
                alpha=float(effective_alpha),
            )
            candidate_sets = lac_prediction_sets(
                probabilities,
                evidence.classes,
                calibration_quantile=calibration_quantile,
            )
            prefix = "selected-alpha" if self.method == "b4_selected" else "alpha"
            method_condition = f"{prefix}-{float(effective_alpha):.4f}"

        frame = self._resolve_candidate_sets(
            evidence.predictions,
            candidate_sets,
            responder,
            mapper,
            singleton_is_direct=self.method != "b3",
            progress_label=(
                f"{self.method.upper()} {self.dataset}/{self.classifier_type}/"
                f"seed-{self.seed:05d}"
            ),
        )
        truth = frame["true_intent"].astype(str).tolist()
        metrics = classification_metrics(
            truth,
            frame["predicted_intent"].tolist(),
            training_labels=evidence.classes,
            unseen_test_label_policy=str(
                self.spec.raw["data_protocol"].get(
                    "unseen_test_label_policy", "report_and_score_incorrect"
                )
            ),
            report_seen_class_accuracy=bool(
                self.spec.raw["data_protocol"].get("report_seen_class_accuracy", True)
            ),
        )
        metrics.update(candidate_set_metrics(truth, candidate_sets))
        metrics.update(
            {
                "mean_turns": float(frame["turns"].mean()),
                "clarification_rate": float((frame["turns"] > 0).mean()),
                "empty_set_fallback_rate": float(
                    (frame["fallback_reason"] == "empty_set").mean()
                ),
                "unmappable_fallback_rate": float(
                    (frame["fallback_reason"] == "unmappable_reply").mean()
                ),
                "mean_latency_ms": float(frame["latency_ms"].mean()),
                "llm_calls": int(frame["llm_calls"].sum()),
                "response_cache_hits": int(frame["response_cache_hits"].sum()),
                "input_tokens": int(frame["input_tokens"].sum()),
                "output_tokens": int(frame["output_tokens"].sum()),
            }
        )
        if self.method == "b4_selected":
            # Alpha selection resolves calibration rows for every candidate
            # alpha. Include those calls in condition-level telemetry; the
            # selected test evaluation alone understates paid cost.
            selection_scores = selection_metadata.get("alpha_selection_scores", [])
            selection_totals = {
                "llm_calls": sum(
                    int(row.get("llm_calls", 0)) for row in selection_scores
                ),
                "response_cache_hits": sum(
                    int(row.get("response_cache_hits", 0)) for row in selection_scores
                ),
                "input_tokens": sum(
                    int(row.get("input_tokens", 0)) for row in selection_scores
                ),
                "output_tokens": sum(
                    int(row.get("output_tokens", 0)) for row in selection_scores
                ),
                "latency_ms": sum(
                    float(row.get("latency_ms", 0.0)) for row in selection_scores
                ),
            }
            metrics.update(
                {
                    "llm_calls": int(
                        metrics["llm_calls"] + selection_totals["llm_calls"]
                    ),
                    "response_cache_hits": int(
                        metrics["response_cache_hits"]
                        + selection_totals["response_cache_hits"]
                    ),
                    "input_tokens": int(
                        metrics["input_tokens"] + selection_totals["input_tokens"]
                    ),
                    "output_tokens": int(
                        metrics["output_tokens"] + selection_totals["output_tokens"]
                    ),
                    "b4_selection_llm_calls": selection_totals["llm_calls"],
                    "b4_selection_cache_hits": selection_totals["response_cache_hits"],
                    "b4_selection_input_tokens": selection_totals["input_tokens"],
                    "b4_selection_output_tokens": selection_totals["output_tokens"],
                    "b4_selection_latency_ms": selection_totals["latency_ms"],
                }
            )
        responder_name = responder.name
        condition = f"{method_condition}--{responder_name}--{self._mode}"
        return self._persist(
            evidence,
            frame,
            metrics,
            condition=condition,
            resume=resume,
            run_metadata={
                "alpha": effective_alpha,
                "responder": responder_name,
                "simulated_user_model": (
                    responder.model
                    if isinstance(responder, CachedOpenAIResponder)
                    else None
                ),
                "simulated_user_protocol_version": (
                    responder.protocol_version
                    if isinstance(responder, CachedOpenAIResponder)
                    else None
                ),
                "simulated_user_grounding": (
                    "leaf_intent_descriptions"
                    if isinstance(responder, CachedOpenAIResponder)
                    else None
                ),
                "intent_inventory_source": (
                    f"config/hierarchies/{self.dataset}_intents.json"
                    if isinstance(responder, CachedOpenAIResponder)
                    else None
                ),
                "simulated_user_request": (
                    chat_request_identity(
                        model=responder.model,
                        temperature=responder.temperature,
                        max_output_tokens=responder.max_output_tokens,
                    )
                    if isinstance(responder, CachedOpenAIResponder)
                    else None
                ),
                "mapping_fallback": "highest_probability_in_set",
                **selection_metadata,
            },
        )

    def _select_b4_alpha(
        self,
        evidence: BackboneEvidence,
        responder,
        mapper: ReplyMapper,
    ) -> tuple[float, dict[str, Any]]:
        """Choose B4 alpha using calibration final-resolution accuracy only."""
        selection_tie_break = str(
            self.spec.raw["baselines"].get("b4_selection_tie_break", "smallest_alpha")
        )
        if selection_tie_break != "smallest_alpha":
            raise ValueError(
                "B4 selection supports only the documented smallest_alpha tie break"
            )
        probabilities = evidence.calibration_probabilities()
        classes = np.asarray(evidence.classes, dtype=object)
        predicted = classes[np.argmax(probabilities, axis=1)]
        source = pd.DataFrame(
            {
                "row_id": evidence.calibration_row_ids,
                "query": evidence.calibration_queries,
                "true_intent": evidence.calibration_labels,
                "predicted_intent": predicted,
            }
        )
        score_by_alpha: dict[float, float] = {}
        selection_rows: list[dict[str, Any]] = []
        progress_label = None
        if all(
            hasattr(self, field) for field in ("dataset", "classifier_type", "seed")
        ):
            progress_label = (
                f"B4 calibration {self.dataset}/{self.classifier_type}/"
                f"seed-{self.seed:05d}"
            )
        for raw_alpha in self.spec.raw["baselines"]["b4_alphas"]:
            alpha = float(raw_alpha)
            quantile = lac_calibration_quantile(
                probabilities,
                evidence.classes,
                evidence.calibration_labels,
                alpha=alpha,
            )
            candidate_sets = lac_prediction_sets(
                probabilities,
                evidence.classes,
                calibration_quantile=quantile,
            )
            resolved = self._resolve_candidate_sets(
                source,
                candidate_sets,
                responder,
                mapper,
                singleton_is_direct=True,
                progress_label=(
                    f"{progress_label}/alpha={alpha:.2f}" if progress_label else None
                ),
            )
            accuracy = float(resolved["correct"].mean())
            score_by_alpha[alpha] = accuracy
            set_metrics = candidate_set_metrics(
                evidence.calibration_labels,
                candidate_sets,
            )
            selection_rows.append(
                {
                    "alpha": alpha,
                    "final_accuracy": accuracy,
                    "mean_turns": float(resolved["turns"].mean()),
                    "llm_calls": int(resolved["llm_calls"].sum()),
                    "response_cache_hits": int(resolved["response_cache_hits"].sum()),
                    "input_tokens": int(resolved["input_tokens"].sum()),
                    "output_tokens": int(resolved["output_tokens"].sum()),
                    "latency_ms": float(resolved["latency_ms"].sum()),
                    **set_metrics,
                }
            )
        selected = select_alpha_by_accuracy(score_by_alpha)
        return selected, {
            "alpha_selection_split": "calibration",
            "alpha_selection_metric": "final_accuracy",
            "alpha_selection_tie_break": selection_tie_break,
            "alpha_selection_scores": selection_rows,
        }

    @staticmethod
    def _resolve_candidate_sets(
        source: pd.DataFrame,
        candidate_sets: Sequence[Sequence[str]],
        responder,
        mapper: ReplyMapper,
        *,
        singleton_is_direct: bool,
        progress_label: str | None = None,
    ) -> pd.DataFrame:
        """Resolve candidate sets with one shared, instrumented interaction path."""
        if len(source) != len(candidate_sets):
            raise ValueError("Source rows and candidate sets must align")
        rows: list[dict[str, Any]] = []
        progress = (
            ProgressReporter(label=progress_label, total=len(source))
            if progress_label
            else None
        )
        for row_number, (_, source_row) in enumerate(source.iterrows()):
            candidates = tuple(str(value) for value in candidate_sets[row_number])
            response = None
            mapping = "direct_singleton"
            fallback_reason = None
            turns = 0
            started = time.perf_counter()
            if not candidates:
                prediction = str(source_row["predicted_intent"])
                mapping = "classifier_fallback"
                fallback_reason = "empty_set"
            elif len(candidates) == 1 and singleton_is_direct:
                prediction = candidates[0]
            else:
                turns = 1
                response = responder(
                    str(source_row["query"]),
                    "Which option best matches what you meant?",
                    candidates,
                )
                prediction, mapping = mapper.map(response, candidates)
                if prediction is None:
                    prediction = candidates[0]
                    fallback_reason = "unmappable_reply"
            latency_ms = (time.perf_counter() - started) * 1000.0
            events = take_events(responder)
            label = str(source_row["true_intent"])
            rows.append(
                {
                    "row_id": int(source_row["row_id"]),
                    "query": str(source_row["query"]),
                    "true_intent": label,
                    "predicted_intent": prediction,
                    "correct": prediction == label,
                    "candidate_set": json.dumps(candidates),
                    "set_contains_oracle": label in candidates,
                    "set_size": len(candidates),
                    "turns": turns,
                    "response": response,
                    "mapping": mapping,
                    "fallback_reason": fallback_reason,
                    "latency_ms": latency_ms,
                    "llm_calls": sum(not event.cache_hit for event in events),
                    "response_cache_hits": sum(event.cache_hit for event in events),
                    "input_tokens": sum(event.input_tokens for event in events),
                    "output_tokens": sum(event.output_tokens for event in events),
                }
            )
            if progress is not None:
                progress.update(
                    row_number + 1,
                    api_calls=sum(not event.cache_hit for event in events),
                    cache_hits=sum(event.cache_hit for event in events),
                    force=row_number + 1 == len(source),
                )
        return pd.DataFrame(rows)

    def _persist(
        self,
        evidence: BackboneEvidence,
        frame: pd.DataFrame,
        metrics: dict,
        *,
        condition: str,
        resume: bool,
        run_metadata: dict,
    ) -> Path:
        store = ArtifactStore(self.project_root, self.spec)
        identity = RunIdentity(
            self.dataset,
            self.classifier_type,
            self.seed,
            self.method,
            condition,
        )
        run_dir = store.run_dir(identity)
        if resume and (run_dir / "run_summary.json").is_file():
            return run_dir
        run_dir = store.begin(
            identity,
            resume=resume,
            extra_manifest={
                "derived_from": str(evidence.run_dir.relative_to(self.project_root)),
                "rows": len(frame),
                **run_metadata,
            },
        )
        frame.to_csv(run_dir / "predictions.csv", index=False)
        store.write_json(run_dir / "metrics.json", metrics)
        store.write_json(
            run_dir / "run_summary.json",
            {
                "status": "complete",
                "metrics": metrics,
                "artifacts": {"predictions": "predictions.csv"},
            },
        )
        return run_dir

    def _response_provider(self, label_descriptions=None):
        if not self.use_openai:
            return FirstOptionResponder()
        llm = self.spec.raw["llm"]
        cache_root = Path(str(llm["response_cache"]))
        if not cache_root.is_absolute():
            cache_root = self.project_root / cache_root
        return CachedOpenAIResponder(
            cache_root=cache_root,
            model=str(llm["simulated_user_model"]),
            temperature=float(llm["temperature"]),
            rate_limit_delay=float(llm["rate_limit_delay_seconds"]),
            max_output_tokens=int(llm["simulated_user_max_output_tokens"]),
            max_retries=int(llm["max_retries"]),
            timeout_seconds=float(llm["request_timeout_seconds"]),
            label_descriptions=label_descriptions,
        )

    @staticmethod
    def _embedder_factory(evidence: BackboneEvidence):
        def load_embedder():
            from src.models.embeddings import SentenceEmbedder

            return SentenceEmbedder.load(evidence.run_dir / "embedder.json")

        return load_embedder

    @property
    def _mode(self) -> str:
        return "smoke" if self.smoke else "full"

    def _validate(self) -> None:
        if self.method not in {
            "b2",
            "b3",
            "b4",
            "b4_selected",
            "b5",
            "b5_top3",
        }:
            raise ValueError("unknown baseline method")
        if self.method == "b2" and self.target_coverage is None:
            raise ValueError("B2 requires target_coverage from the matching BGC run")
        if self.method == "b4" and self.alpha is None:
            raise ValueError("B4 requires alpha")
        if self.method == "b4_selected" and self.alpha is not None:
            raise ValueError("B4 selected chooses alpha; do not pass one explicitly")
        if (
            self.method in {"b3", "b4", "b4_selected"}
            and not self.smoke
            and not self.use_openai
        ):
            raise ValueError("Full interactive baselines require --use-openai")
        if self.method in {"b5", "b5_top3"} and not self.smoke and not self.use_openai:
            raise ValueError("Full direct-LLM baseline requires --use-openai")
        if self.direct_classifier_model is not None and self.method not in {
            "b5",
            "b5_top3",
        }:
            raise ValueError("direct_classifier_model is only valid for direct B5")
        if (
            self.direct_classifier_model is not None
            and not str(self.direct_classifier_model).strip()
        ):
            raise ValueError("direct_classifier_model must not be empty")


def map_label_response(response: str, labels: Sequence[str]) -> str | None:
    """Accept one unambiguous exact or contained label from an LLM response."""
    normalised_response = ReplyMapper._normalise(response)
    exact = [
        label
        for label in labels
        if ReplyMapper._normalise(label) == normalised_response
    ]
    if len(exact) == 1:
        return exact[0]
    contained = [
        label
        for label in labels
        if ReplyMapper._normalise(label) in normalised_response
    ]
    return contained[0] if len(contained) == 1 else None


def parse_ranked_labels(
    response: str, labels: Sequence[str], *, k: int
) -> tuple[str, ...]:
    """Parse the strict JSON top-k contract used by direct B5 Multi."""
    try:
        value = json.loads(str(response).strip())
    except json.JSONDecodeError:
        return ()
    if not isinstance(value, dict) or set(value) != {"labels"}:
        return ()
    raw_labels = value.get("labels")
    if not isinstance(raw_labels, list) or len(raw_labels) != k:
        return ()
    allowed = {str(label) for label in labels}
    parsed = tuple(str(label).strip() for label in raw_labels)
    if any(label not in allowed for label in parsed) or len(set(parsed)) != k:
        return ()
    return parsed
