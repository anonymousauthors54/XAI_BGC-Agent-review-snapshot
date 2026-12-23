"""Versioned execution of BGC hybrid and mechanism-ablation conditions."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.hierarchy_loader import load_hierarchy_from_json
from src.hybrid import (
    FlatQuestionPolicy,
    HierarchyQuestionPolicy,
    HybridResolver,
    ResolutionConfig,
    ResolutionResult,
    create_combiner,
)
from src.models.ds_mass_function import DSMassFunction
from src.utils.openai_runtime import chat_request_identity

from .artifacts import ArtifactStore, RunIdentity
from .baselines import candidate_set_metrics
from .calibration import validate_leaf_thresholds
from .evidence import BackboneEvidence, load_backbone_evidence
from .intent_inventory import load_leaf_intent_descriptions
from .metrics import classification_metrics
from .progress import ProgressReporter
from .responders import CachedOpenAIResponder, FirstOptionResponder, take_events
from .spec import ExperimentSpec

INTERACTION_TRACE_SCHEMA_VERSION = 2


def _path_for_manifest(path: Path, project_root: Path) -> str:
    """Keep derived-artifact paths readable when a backbone is external."""
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def interaction_trace(
    result: ResolutionResult, response_events: Sequence[object]
) -> dict[str, Any]:
    """Serialize the complete BGC decision trajectory for one benchmark row.

    BGC converts the raw reply directly into DS evidence; it does not apply the
    option-selection mapper used by the CICC baseline.  The trace records that
    fact and persists the resulting reply mass, rather than inventing a mapping
    route that the algorithm did not execute.
    """
    if response_events and len(response_events) != len(result.turns):
        raise ValueError(
            "response-event count must equal clarification-turn count when events are recorded"
        )
    events = list(response_events) if response_events else [None] * len(result.turns)
    turns = []
    for turn, event in zip(result.turns, events, strict=True):
        turns.append(
            {
                "index": turn.index,
                "policy_action": (
                    "choice_clarification" if turn.options else "open_rephrase"
                ),
                "rendered_question": turn.question,
                "options": list(turn.options),
                "provider_options": list(turn.provider_options),
                "scope": turn.scope,
                "conversation_history_before": turn.conversation_history_before,
                "raw_response": turn.response,
                "reply_evidence_mode": "raw_response_to_ds_mass",
                "reply_mass": turn.reply_mass,
                "mass_before": turn.mass_before,
                "belief_before": turn.belief_before,
                "confident_leaves_before": [
                    list(value) for value in turn.confident_leaves_before
                ],
                "confident_internal_before": [
                    list(value) for value in turn.confident_internal_before
                ],
                "mass_after": turn.mass_after,
                "belief_after": turn.belief_after,
                "conflict": turn.conflict,
                "total_conflict": turn.total_conflict,
                "response_event": asdict(event) if event is not None else None,
            }
        )
    return {
        "schema_version": INTERACTION_TRACE_SCHEMA_VERSION,
        "initial_state": {
            "mass": result.initial_mass,
            "belief": result.initial_belief,
            "confident_leaves": [
                list(value) for value in result.initial_confident_leaves
            ],
            "confident_internal": [
                list(value) for value in result.initial_confident_internal
            ],
        },
        "turns": turns,
        "terminal_state": {
            "predicted_intent": result.predicted_intent,
            "confidence": result.confidence,
            "status": result.status,
            "fallback_reason": result.fallback_reason,
            "mass": result.final_mass,
            "belief": result.final_belief,
        },
    }


class LazyEmbedder:
    """Load a saved embedder only if a clarification reply needs encoding."""

    def __init__(self, factory) -> None:
        self._factory = factory
        self._embedder = None

    def get_embedding(self, text: str) -> np.ndarray:
        if self._embedder is None:
            self._embedder = self._factory()
        return self._embedder.get_embedding(text)


class HybridExperiment:
    """Evaluate one explicit hybrid or ablation condition."""

    def __init__(
        self,
        *,
        project_root: str | Path,
        spec: ExperimentSpec,
        dataset: str,
        classifier_type: str,
        seed: int,
        turns: int,
        combiner: str,
        question_policy: str,
        include_internal_thresholds: bool,
        smoke: bool,
        use_openai: bool,
        evidence: BackboneEvidence | None = None,
        row_ids: Sequence[int] | None = None,
        run_label: str | None = None,
        backbone_artifact_dir: str | Path | None = None,
        backbone_cache_root: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.spec = spec
        self.dataset = dataset
        self.classifier_type = classifier_type
        self.seed = seed
        self.turns = turns
        self.combiner_name = combiner
        self.question_policy_name = question_policy
        self.include_internal_thresholds = include_internal_thresholds
        self.smoke = smoke
        self.use_openai = use_openai
        self._evidence = evidence
        self.row_ids = (
            tuple(int(row_id) for row_id in row_ids) if row_ids is not None else None
        )
        self.run_label = run_label
        self.backbone_artifact_dir = (
            Path(backbone_artifact_dir).expanduser().resolve()
            if backbone_artifact_dir is not None
            else None
        )
        self.backbone_cache_root = (
            Path(backbone_cache_root).expanduser().resolve()
            if backbone_cache_root is not None
            else None
        )
        self._validate()

    def run(self, *, resume: bool = False) -> Path:
        """Run one condition against the matching immutable B1 artifact."""
        store = ArtifactStore(self.project_root, self.spec)
        method = f"bgc_k{self.turns}"
        threshold_scope = (
            "all_nodes" if self.include_internal_thresholds else "leaf_only"
        )
        responder_name = (
            CachedOpenAIResponder.name if self.use_openai else FirstOptionResponder.name
        )
        mode_label = self.run_label or ("smoke" if self.smoke else "full")
        condition = (
            f"{self.question_policy_name}--{self.combiner_name}--"
            f"{threshold_scope}--{responder_name}--{mode_label}"
        )
        identity = RunIdentity(
            self.dataset,
            self.classifier_type,
            self.seed,
            method,
            condition,
        )
        run_dir = store.run_dir(identity)
        if resume and (run_dir / "run_summary.json").is_file():
            store.assert_resume_compatible(run_dir)
            return run_dir

        # Check the immutable target before loading the dataset, model, or
        # OpenAI responder. Restarting a notebook must not repeat expensive
        # setup for conditions that already have a completed artifact.
        evidence = self._evidence or load_backbone_evidence(
            project_root=self.project_root,
            spec=self.spec,
            dataset=self.dataset,
            classifier_type=self.classifier_type,
            seed=self.seed,
            smoke=self.smoke,
            backbone_artifact_dir=self.backbone_artifact_dir,
            backbone_cache_root=self.backbone_cache_root,
        )
        backbone_dir = evidence.run_dir

        backbone_manifest = evidence.manifest
        predictions = evidence.predictions
        initial_probabilities = evidence.test_probabilities()
        if self.row_ids is not None:
            positions_by_row_id = {
                int(row_id): position
                for position, row_id in enumerate(predictions["row_id"])
            }
            missing = sorted(set(self.row_ids) - set(positions_by_row_id))
            if missing:
                raise ValueError(
                    f"Requested row_ids are not in the test split: {missing}"
                )
            positions = [positions_by_row_id[row_id] for row_id in self.row_ids]
            predictions = predictions.iloc[positions].reset_index(drop=True)
            initial_probabilities = initial_probabilities[positions]
        thresholds_raw = json.loads(
            (backbone_dir / "thresholds.json").read_text(encoding="utf-8")
        )
        thresholds = {
            node: float(record["threshold"]) for node, record in thresholds_raw.items()
        }

        classifier = evidence.classifier
        hierarchy = load_hierarchy_from_json(
            self.project_root / "config/hierarchies" / f"{self.dataset}_hierarchy.json"
        )
        minimum_threshold = float(
            self.spec.raw.get("calibration", {}).get("minimum_threshold", 0.01)
        )
        allow_zero_thresholds = bool(
            self.spec.raw.get("calibration", {}).get("allow_zero_thresholds", False)
        )
        allow_non_committing_cell = bool(
            self.spec.raw.get("calibration", {}).get("allow_non_committing_cell", False)
        )
        validate_leaf_thresholds(
            thresholds,
            [node for node, children in hierarchy.items() if not children],
            minimum_threshold=minimum_threshold,
            allow_zero=allow_zero_thresholds,
            allow_non_committing_cell=allow_non_committing_cell,
        )

        def load_embedder():
            from src.models.embeddings import SentenceEmbedder

            return SentenceEmbedder.load(backbone_dir / "embedder.json")

        engine = DSMassFunction(
            intent_embeddings={node: np.empty(0) for node in hierarchy},
            hierarchy=hierarchy,
            classifier=classifier,
            custom_thresholds=thresholds,
            enable_belief_tracking=False,
            embedder=LazyEmbedder(load_embedder),
            topology_semantics=str(
                self.spec.raw.get("hybrid", {}).get("topology_semantics", "current")
            ),
            option_order=str(
                self.spec.raw.get("hybrid", {}).get("option_order", "deterministic")
            ),
            option_seed=self.seed,
        )
        if self.use_openai:
            llm = self.spec.raw["llm"]
            cache_root = Path(str(llm["response_cache"]))
            if not cache_root.is_absolute():
                cache_root = self.project_root / cache_root
            response_provider = CachedOpenAIResponder(
                cache_root=cache_root,
                model=str(llm["simulated_user_model"]),
                temperature=float(llm["temperature"]),
                rate_limit_delay=float(llm["rate_limit_delay_seconds"]),
                max_output_tokens=int(llm["simulated_user_max_output_tokens"]),
                max_retries=int(llm["max_retries"]),
                timeout_seconds=float(llm["request_timeout_seconds"]),
                label_descriptions=load_leaf_intent_descriptions(
                    self.project_root, self.dataset, evidence.classes
                ),
            )
        else:
            response_provider = FirstOptionResponder()
        responder_protocol_version = getattr(
            response_provider, "protocol_version", "unknown"
        )
        policies = {
            "hierarchy": HierarchyQuestionPolicy,
            "flat_top_k": FlatQuestionPolicy,
        }
        resolver = HybridResolver(
            engine=engine,
            response_provider=response_provider,
            question_policy=policies[self.question_policy_name](),
            combiner=create_combiner(self.combiner_name),
            config=ResolutionConfig(
                max_turns=self.turns,
                include_internal_thresholds=self.include_internal_thresholds,
                max_options=int(self.spec.raw["hybrid"]["max_options"]),
                option_rendering=str(
                    self.spec.raw.get("hybrid", {}).get("option_rendering", "separate")
                ),
            ),
        )

        rows: list[dict[str, Any]] = []
        candidate_sets: list[tuple[str, ...]] = []
        started = time.perf_counter()
        progress = ProgressReporter(
            label=(
                f"BGC {self.dataset}/{self.classifier_type}/"
                f"seed-{self.seed:05d}/K={self.turns}"
            ),
            total=len(predictions),
        )
        for row_number, (_, row) in enumerate(predictions.iterrows()):
            initial_mass = engine.mass_from_probabilities(
                initial_probabilities[row_number]
            )
            row_started = time.perf_counter()
            result = resolver.resolve(
                str(row["query"]),
                initial_mass=initial_mass,
            )
            latency_ms = (time.perf_counter() - row_started) * 1000.0
            response_events = take_events(response_provider)
            option_sets = [list(turn.options) for turn in result.turns]
            complete_trace = interaction_trace(result, response_events)
            true_intent = str(row["true_intent"])
            # A final-decision method's candidate set is the single label it
            # commits to; an abstention returns the empty set.  This is the
            # convention baseline_run.py already uses for B4 and B5, so the set
            # columns stay comparable across every arm in the table.
            candidate_set: tuple[str, ...] = (
                () if result.predicted_intent is None else (result.predicted_intent,)
            )
            candidate_sets.append(candidate_set)
            rows.append(
                {
                    "row_id": int(row["row_id"]),
                    "query": str(row["query"]),
                    "true_intent": true_intent,
                    "predicted_intent": result.predicted_intent,
                    "correct": result.predicted_intent == true_intent,
                    "status": result.status,
                    "confidence": result.confidence,
                    "fallback_reason": result.fallback_reason,
                    "candidate_set": json.dumps(candidate_set),
                    "set_contains_oracle": true_intent in candidate_set,
                    "set_size": len(candidate_set),
                    "turns": len(result.turns),
                    "asked": bool(result.turns),
                    "option_sets": json.dumps(option_sets),
                    "questions": json.dumps([turn.question for turn in result.turns]),
                    "responses": json.dumps([turn.response for turn in result.turns]),
                    "scopes": json.dumps([turn.scope for turn in result.turns]),
                    "conflicts": json.dumps([turn.conflict for turn in result.turns]),
                    "reply_masses": json.dumps(
                        [turn.reply_mass for turn in result.turns], sort_keys=True
                    ),
                    "mass_trace": json.dumps(
                        {
                            "initial_mass": result.initial_mass,
                            "turns": [
                                {
                                    "turn": turn.index,
                                    "mass_before": turn.mass_before,
                                    "mass_after": turn.mass_after,
                                }
                                for turn in result.turns
                            ],
                            "final_mass": result.final_mass,
                        },
                        sort_keys=True,
                    ),
                    "interaction_trace_schema_version": INTERACTION_TRACE_SCHEMA_VERSION,
                    "interaction_trace": json.dumps(complete_trace, sort_keys=True),
                    "belief_trace": json.dumps(
                        [
                            {"turn": 0, "belief": result.turns[0].belief_before}
                            if result.turns
                            else {"turn": 0, "belief": result.final_belief},
                            *[
                                {"turn": turn.index, "belief": turn.belief_after}
                                for turn in result.turns
                            ],
                        ]
                    ),
                    "total_conflict": any(turn.total_conflict for turn in result.turns),
                    "latency_ms": latency_ms,
                    "llm_calls": sum(not event.cache_hit for event in response_events),
                    "response_cache_hits": sum(
                        event.cache_hit for event in response_events
                    ),
                    "input_tokens": sum(
                        event.input_tokens for event in response_events
                    ),
                    "output_tokens": sum(
                        event.output_tokens for event in response_events
                    ),
                    "llm_latency_ms": sum(
                        event.latency_ms for event in response_events
                    ),
                    "seen_in_training": bool(row["seen_in_training"]),
                }
            )
            progress.update(
                row_number + 1,
                api_calls=sum(not event.cache_hit for event in response_events),
                cache_hits=sum(event.cache_hit for event in response_events),
                force=row_number + 1 == len(predictions),
            )
        elapsed = time.perf_counter() - started
        frame = pd.DataFrame(rows)
        metrics = classification_metrics(
            frame["true_intent"].tolist(),
            [
                None if pd.isna(value) else str(value)
                for value in frame["predicted_intent"].tolist()
            ],
            training_labels=tuple(str(value) for value in classifier.get_classes()),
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
                "mean_turns": float(frame["turns"].mean()),
                "clarification_rate": float(frame["asked"].mean()),
                "mean_latency_ms": float(frame["latency_ms"].mean()),
                "total_seconds": elapsed,
                "total_conflict_rate": float(frame["total_conflict"].mean()),
                "max_observed_turns": int(frame["turns"].max()),
                "llm_calls": int(frame["llm_calls"].sum()),
                "response_cache_hits": int(frame["response_cache_hits"].sum()),
                "input_tokens": int(frame["input_tokens"].sum()),
                "output_tokens": int(frame["output_tokens"].sum()),
                "llm_latency_ms": float(frame["llm_latency_ms"].sum()),
            }
        )
        # set_coverage equals final_accuracy for a final-decision arm, and both
        # average_set_size and singleton_rate equal coverage.  They are emitted
        # anyway so the benchmark table has no empty cells for these columns.
        metrics.update(
            candidate_set_metrics(frame["true_intent"].tolist(), candidate_sets)
        )

        run_dir = store.begin(
            identity,
            resume=resume,
            extra_manifest={
                "derived_from": _path_for_manifest(backbone_dir, self.project_root),
                "backbone_external_artifact": self.backbone_artifact_dir is not None,
                "backbone_source_sha256": backbone_manifest.get("source_sha256"),
                "backbone_executable_source_sha256": backbone_manifest.get(
                    "executable_source_sha256"
                ),
                "backbone_experiment_id": backbone_manifest.get("experiment_id"),
                "backbone_spec_sha256": backbone_manifest["spec_sha256"],
                "combination_rule": self.combiner_name,
                "question_policy": self.question_policy_name,
                "include_internal_thresholds": self.include_internal_thresholds,
                "topology_semantics": engine.topology_semantics,
                "option_order": engine.option_order,
                "option_rendering": resolver.config.option_rendering,
                "responder": responder_name,
                "responder_protocol_version": responder_protocol_version,
                "simulated_user_grounding": (
                    "leaf_intent_descriptions" if self.use_openai else None
                ),
                "intent_inventory_source": (
                    f"config/hierarchies/{self.dataset}_intents.json"
                    if self.use_openai
                    else None
                ),
                "simulated_user_model": (
                    str(self.spec.raw["llm"]["simulated_user_model"])
                    if self.use_openai
                    else None
                ),
                "simulated_user_request": (
                    chat_request_identity(
                        model=str(self.spec.raw["llm"]["simulated_user_model"]),
                        temperature=float(self.spec.raw["llm"]["temperature"]),
                        max_output_tokens=int(
                            self.spec.raw["llm"]["simulated_user_max_output_tokens"]
                        ),
                    )
                    if self.use_openai
                    else None
                ),
                # Record non-secret transport controls alongside the effective
                # request parameters. The API key itself is never persisted.
                "simulated_user_transport": (
                    {
                        "base_url": os.getenv(
                            "OPENAI_BASE_URL", "https://api.openai.com/v1"
                        ),
                        "rate_limit_delay_seconds": float(
                            self.spec.raw["llm"]["rate_limit_delay_seconds"]
                        ),
                        "max_retries": int(self.spec.raw["llm"]["max_retries"]),
                        "request_timeout_seconds": float(
                            self.spec.raw["llm"]["request_timeout_seconds"]
                        ),
                    }
                    if self.use_openai
                    else None
                ),
                "turn_budget": self.turns,
                "canonical_engine": "src.models.ds_mass_function.DSMassFunction",
                "interaction_trace_schema_version": INTERACTION_TRACE_SCHEMA_VERSION,
                "interaction_trace_fields": [
                    "rendered_question",
                    "options",
                    "scope",
                    "provider_options",
                    "conversation_history_before",
                    "raw_response",
                    "reply_mass",
                    "mass_before",
                    "belief_before",
                    "mass_after",
                    "belief_after",
                    "confident_leaves_before",
                    "confident_internal_before",
                    "conflict",
                    "response_event",
                    "terminal_state",
                ],
                "rows": len(frame),
                "row_ids": list(self.row_ids) if self.row_ids is not None else None,
                "run_label": self.run_label,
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

    def _validate(self) -> None:
        if self.dataset not in self.spec.datasets:
            raise ValueError(f"Dataset {self.dataset!r} is not enabled")
        if self.classifier_type not in self.spec.classifiers:
            raise ValueError(f"Classifier {self.classifier_type!r} is not enabled")
        if self.seed not in self.spec.random_seeds:
            raise ValueError(f"Seed {self.seed} is not enabled")
        if self.turns not in self.spec.raw["hybrid"]["turn_budgets"]:
            raise ValueError(f"Turn budget {self.turns} is not enabled")
        if self.combiner_name not in self.spec.combination_rules:
            raise ValueError(f"Combination rule {self.combiner_name!r} is not enabled")
        if (
            self.question_policy_name
            not in self.spec.raw["hybrid"]["question_policies"]
        ):
            raise ValueError(
                f"Question policy {self.question_policy_name!r} is not enabled"
            )
        if not self.smoke and not self.use_openai:
            raise ValueError(
                "The deterministic responder is for smoke tests only; "
                "full hybrid runs require --use-openai"
            )
        if self.run_label is not None and self.run_label != "pilot":
            raise ValueError("run_label must be 'pilot' when provided")
        if self.run_label == "pilot" and self.row_ids is None:
            raise ValueError("pilot runs require an explicit row_ids subset")
        if self.run_label == "pilot" and self.smoke:
            raise ValueError("pilot runs must use full B1 artifacts, not smoke data")
        if self.run_label == "pilot" and not self.use_openai:
            raise ValueError("pilot runs require --use-openai")
        if self.row_ids is not None:
            if not self.row_ids:
                raise ValueError("row_ids must contain at least one row")
            if len(set(self.row_ids)) != len(self.row_ids):
                raise ValueError("row_ids must not contain duplicates")
