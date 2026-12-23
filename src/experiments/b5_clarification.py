"""Pure B5 LLM clarification benchmark with explicit K=1/K=5 semantics.

The controller receives the full label inventory and dialogue only. It does
not consume B1 probabilities, thresholds, hierarchy routing, or DS state.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .artifacts import ArtifactStore, RunIdentity
from .baselines import candidate_set_metrics
from .evidence import BackboneEvidence, load_backbone_evidence
from .intent_inventory import load_leaf_intent_descriptions
from .metrics import classification_metrics
from .progress import ProgressReporter
from .responders import (
    CachedOpenAIClarificationController,
    CachedOpenAIResponder,
    ClarificationDecision,
    ClarificationProtocolError,
    FirstOptionResponder,
    take_events,
)
from .spec import ExperimentSpec


class DeterministicClarificationController:
    """Smoke-only controller that commits the first available intent."""

    name = "deterministic_clarification_smoke"
    protocol_version = "b5-clarification-controller-smoke-v1"

    def __init__(self) -> None:
        self.events: list[Any] = []

    def __call__(
        self,
        query: str,
        labels: tuple[str, ...],
        *,
        conversation_history: str,
        turn_index: int,
        max_turns: int,
    ) -> ClarificationDecision:
        del query, conversation_history, turn_index, max_turns
        return ClarificationDecision("commit", labels[0], None, (), "smoke")


class B5ClarificationExperiment:
    """Run one LLM-controller condition without changing canonical B5/BGC."""

    def __init__(
        self,
        *,
        project_root: str | Path,
        spec: ExperimentSpec,
        dataset: str,
        classifier_type: str,
        seed: int,
        turns: int,
        controller_model: str,
        direct_classifier_model: str | None,
        smoke: bool,
        use_openai: bool,
        evidence: BackboneEvidence | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.spec = spec
        self.dataset = dataset
        self.classifier_type = classifier_type
        self.seed = seed
        self.turns = int(turns)
        self.controller_model = controller_model
        self.direct_classifier_model = direct_classifier_model or str(
            spec.raw["llm"]["direct_classifier_model"]
        )
        self.smoke = smoke
        self.use_openai = use_openai
        self._evidence = evidence
        self._validate()

    def run(self, *, resume: bool = False) -> Path:
        store = ArtifactStore(self.project_root, self.spec)
        mode = "smoke" if self.smoke else "full"
        condition = (
            f"controller-{self.controller_model}--"
            f"responder-{self.spec.raw['llm']['simulated_user_model']}--{mode}"
        )
        identity = RunIdentity(
            self.dataset,
            self.classifier_type,
            self.seed,
            f"b5_clarification_k{self.turns}",
            condition,
        )
        run_dir = store.run_dir(identity)
        if resume and (run_dir / "run_summary.json").is_file():
            store.assert_resume_compatible(run_dir)
            return run_dir

        evidence = self._evidence or load_backbone_evidence(
            project_root=self.project_root,
            spec=self.spec,
            dataset=self.dataset,
            classifier_type=self.classifier_type,
            seed=self.seed,
            smoke=self.smoke,
        )
        labels = tuple(str(label) for label in evidence.classes)
        descriptions = load_leaf_intent_descriptions(
            self.project_root,
            self.dataset,
            labels,
        )
        controller = self._controller(descriptions)
        responder = self._responder(descriptions)
        rows: list[dict[str, Any]] = []
        candidate_sets: list[tuple[str, ...]] = []
        progress = ProgressReporter(
            label=(
                f"B5 clarification {self.dataset}/{self.classifier_type}/"
                f"seed-{self.seed:05d}/K={self.turns}"
            ),
            total=len(evidence.predictions),
        )
        for row_number, (_, source) in enumerate(evidence.predictions.iterrows()):
            started = time.perf_counter()
            result = self._resolve(
                str(source["query"]),
                labels,
                controller,
                responder,
            )
            controller_events = take_events(controller)
            responder_events = take_events(responder)
            true_intent = str(source["true_intent"])
            # Same convention as B4/B5 and BGC: a final-decision arm's candidate
            # set is its single returned label, empty when it declines to answer.
            candidate_set: tuple[str, ...] = (
                () if result["label"] is None else (str(result["label"]),)
            )
            candidate_sets.append(candidate_set)
            rows.append(
                {
                    "row_id": int(source["row_id"]),
                    "query": str(source["query"]),
                    "true_intent": true_intent,
                    "predicted_intent": result["label"],
                    "correct": result["label"] == true_intent,
                    "status": result["status"],
                    "fallback_reason": result["fallback_reason"],
                    "candidate_set": json.dumps(candidate_set),
                    "set_contains_oracle": true_intent in candidate_set,
                    "set_size": len(candidate_set),
                    "turns": result["turns"],
                    "asked": result["turns"] > 0,
                    "questions": json.dumps(result["questions"]),
                    "options": json.dumps(result["options"]),
                    "responses": json.dumps(result["responses"]),
                    "controller_outputs": json.dumps(result["controller_outputs"]),
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                    "controller_llm_calls": sum(
                        not event.cache_hit for event in controller_events
                    ),
                    "controller_cache_hits": sum(
                        event.cache_hit for event in controller_events
                    ),
                    "responder_llm_calls": sum(
                        not event.cache_hit for event in responder_events
                    ),
                    "responder_cache_hits": sum(
                        event.cache_hit for event in responder_events
                    ),
                    "input_tokens": sum(
                        event.input_tokens
                        for event in (*controller_events, *responder_events)
                    ),
                    "output_tokens": sum(
                        event.output_tokens
                        for event in (*controller_events, *responder_events)
                    ),
                }
            )
            progress.update(
                row_number + 1,
                api_calls=sum(
                    not event.cache_hit
                    for event in (*controller_events, *responder_events)
                ),
                cache_hits=sum(
                    event.cache_hit for event in (*controller_events, *responder_events)
                ),
                force=row_number + 1 == len(evidence.predictions),
            )

        frame = pd.DataFrame(rows)
        truth = frame["true_intent"].astype(str).tolist()
        predicted = [
            None if pd.isna(value) else str(value)
            for value in frame["predicted_intent"].tolist()
        ]
        metrics = classification_metrics(
            truth,
            predicted,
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
                "mean_turns": float(frame["turns"].mean()),
                "clarification_rate": float(frame["asked"].mean()),
                "turn_budget": self.turns,
                "model_abstention_rate": float(
                    (frame["fallback_reason"] == "model_abstain").mean()
                ),
                "invalid_controller_rate": float(
                    (frame["fallback_reason"] == "invalid_controller_response").mean()
                ),
                "controller_llm_calls": int(frame["controller_llm_calls"].sum()),
                "controller_cache_hits": int(frame["controller_cache_hits"].sum()),
                "responder_llm_calls": int(frame["responder_llm_calls"].sum()),
                "responder_cache_hits": int(frame["responder_cache_hits"].sum()),
                "llm_calls": int(
                    frame["controller_llm_calls"].sum()
                    + frame["responder_llm_calls"].sum()
                ),
                "response_cache_hits": int(
                    frame["controller_cache_hits"].sum()
                    + frame["responder_cache_hits"].sum()
                ),
                "input_tokens": int(frame["input_tokens"].sum()),
                "output_tokens": int(frame["output_tokens"].sum()),
                "mean_latency_ms": float(frame["latency_ms"].mean()),
            }
        )
        metrics.update(candidate_set_metrics(truth, candidate_sets))
        run_dir = store.begin(
            identity,
            resume=resume,
            extra_manifest={
                "derived_from": str(evidence.run_dir.relative_to(self.project_root)),
                "controller": controller.name,
                "controller_protocol_version": controller.protocol_version,
                "controller_model": self.controller_model,
                "direct_classifier_model": self.direct_classifier_model,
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
                "turn_budget": self.turns,
                "rows": len(frame),
                "protocol_family": "pure_b5_clarification",
                "uses_b1_probabilities": False,
                "uses_thresholds": False,
                "uses_hierarchy": False,
                "uses_ds_state": False,
                "canonical_b5_untouched": True,
                "label_inventory_source": (
                    f"config/hierarchies/{self.dataset}_intents.json"
                ),
                "prompt_protocol": "b5-clarification-controller-v2-described",
                "simulated_user_grounding": (
                    "leaf_intent_descriptions"
                    if isinstance(responder, CachedOpenAIResponder)
                    else None
                ),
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

    def _resolve(self, query, labels, controller, responder):
        history = [f"User: {query}"]
        questions: list[str] = []
        options_trace: list[list[str]] = []
        responses: list[str] = []
        controller_outputs: list[str] = []
        for turn_index in range(self.turns + 1):
            try:
                decision = controller(
                    query,
                    labels,
                    conversation_history="\n".join(history),
                    turn_index=turn_index,
                    max_turns=self.turns,
                )
            except ClarificationProtocolError:
                return {
                    "label": None,
                    "status": "unresolved",
                    "fallback_reason": "invalid_controller_response",
                    "turns": len(questions),
                    "questions": questions,
                    "options": options_trace,
                    "responses": responses,
                    "controller_outputs": controller_outputs,
                }
            controller_outputs.append(decision.raw_text)
            if decision.action == "commit":
                return {
                    "label": decision.label,
                    "status": "committed",
                    "fallback_reason": None,
                    "turns": len(questions),
                    "questions": questions,
                    "options": options_trace,
                    "responses": responses,
                    "controller_outputs": controller_outputs,
                }
            if decision.action == "abstain":
                return {
                    "label": None,
                    "status": "unresolved",
                    "fallback_reason": "model_abstain",
                    "turns": len(questions),
                    "questions": questions,
                    "options": options_trace,
                    "responses": responses,
                    "controller_outputs": controller_outputs,
                }
            if len(questions) >= self.turns:
                break
            questions.append(str(decision.question))
            options_trace.append(list(decision.options))
            history.append(f"Chatbot: {decision.question}")
            response = responder(
                query,
                str(decision.question),
                decision.options,
                conversation_history="\n".join(history),
            )
            responses.append(response)
            history.append(f"User: {response}")
        return {
            "label": None,
            "status": "unresolved",
            "fallback_reason": "turn_budget_exhausted",
            "turns": len(questions),
            "questions": questions,
            "options": options_trace,
            "responses": responses,
            "controller_outputs": controller_outputs,
        }

    def _controller(self, descriptions):
        if self.smoke and not self.use_openai:
            return DeterministicClarificationController()
        llm = self.spec.raw["llm"]
        cache_root = Path(str(llm["response_cache"]))
        if not cache_root.is_absolute():
            cache_root = self.project_root / cache_root
        return CachedOpenAIClarificationController(
            cache_root=cache_root / "b5_clarification_controller",
            model=self.controller_model,
            temperature=float(llm.get("b5_clarification_controller_temperature", 0.0)),
            max_output_tokens=int(
                llm.get("b5_clarification_controller_max_output_tokens", 256)
            ),
            label_descriptions=descriptions,
            max_retries=int(llm["max_retries"]),
            timeout_seconds=float(llm["request_timeout_seconds"]),
        )

    def _responder(self, label_descriptions):
        if self.smoke and not self.use_openai:
            return FirstOptionResponder()
        llm = self.spec.raw["llm"]
        cache_root = Path(str(llm["response_cache"]))
        if not cache_root.is_absolute():
            cache_root = self.project_root / cache_root
        return CachedOpenAIResponder(
            cache_root=cache_root / "b5_clarification_responder",
            model=str(llm["simulated_user_model"]),
            temperature=float(llm["temperature"]),
            rate_limit_delay=float(llm["rate_limit_delay_seconds"]),
            max_output_tokens=int(llm["simulated_user_max_output_tokens"]),
            max_retries=int(llm["max_retries"]),
            timeout_seconds=float(llm["request_timeout_seconds"]),
            label_descriptions=label_descriptions,
        )

    def _validate(self):
        if self.dataset not in self.spec.datasets:
            raise ValueError(f"Dataset {self.dataset!r} is not enabled")
        if self.classifier_type not in self.spec.classifiers:
            raise ValueError(f"Classifier {self.classifier_type!r} is not enabled")
        if self.seed not in self.spec.random_seeds:
            raise ValueError(f"Seed {self.seed} is not enabled")
        if self.turns not in {1, 5}:
            raise ValueError("B5 clarification supports only K=1 or K=5")
        if not self.controller_model.strip():
            raise ValueError("controller_model must not be empty")
        if self.smoke and self.use_openai:
            raise ValueError("smoke clarification runs must not call OpenAI")
        if not self.smoke and not self.use_openai:
            raise ValueError("full B5 clarification requires --use-openai")
        if self.controller_model != self.direct_classifier_model:
            raise ValueError(
                "B5 direct and clarification arms must use the same classifier model: "
                f"{self.controller_model!r} != {self.direct_classifier_model!r}"
            )
