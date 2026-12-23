"""Experiment orchestration around the canonical ``DSMassFunction`` engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .combination import MassCombiner

if TYPE_CHECKING:
    from src.models.ds_mass_function import DSMassFunction


@dataclass(frozen=True)
class ResolutionConfig:
    """Configuration for one hybrid evaluation condition."""

    max_turns: int = 5
    include_internal_thresholds: bool = False
    max_options: int = 3
    option_rendering: str = "separate"

    def __post_init__(self) -> None:
        if self.max_turns < 0:
            raise ValueError("max_turns must be non-negative")
        if self.max_options < 2:
            raise ValueError("max_options must be at least 2")
        if self.option_rendering not in {"separate", "embedded"}:
            raise ValueError("option_rendering must be 'separate' or 'embedded'")


@dataclass(frozen=True)
class DecisionState:
    """A read-only view derived through ``DSMassFunction`` methods."""

    mass: dict[str, float]
    belief: dict[str, float]
    confident_leaves: tuple[tuple[str, float], ...]
    confident_internal: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class ClarificationPrompt:
    """Machine-readable clarification question."""

    question: str
    options: tuple[str, ...]
    scope: str | None


@dataclass(frozen=True)
class ResolutionTurn:
    """Complete, persistable telemetry for one clarification update."""

    index: int
    question: str
    options: tuple[str, ...]
    provider_options: tuple[str, ...]
    scope: str | None
    conversation_history_before: str
    response: str
    reply_mass: dict[str, float]
    conflict: float
    total_conflict: bool
    mass_before: dict[str, float]
    mass_after: dict[str, float]
    belief_before: dict[str, float]
    belief_after: dict[str, float]
    confident_leaves_before: tuple[tuple[str, float], ...]
    confident_internal_before: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class ResolutionResult:
    """Final outcome and complete decision trace."""

    query: str
    predicted_intent: str | None
    confidence: float
    status: str
    initial_mass: dict[str, float]
    initial_belief: dict[str, float]
    initial_confident_leaves: tuple[tuple[str, float], ...]
    initial_confident_internal: tuple[tuple[str, float], ...]
    final_mass: dict[str, float]
    final_belief: dict[str, float]
    turns: tuple[ResolutionTurn, ...] = field(default_factory=tuple)
    fallback_reason: str | None = None


class QuestionPolicy(ABC):
    """Strategy interface; all topology and belief operations stay in DS."""

    name: str

    @abstractmethod
    def create(
        self,
        engine: DSMassFunction,
        state: DecisionState,
        *,
        max_options: int,
    ) -> ClarificationPrompt:
        """Create a prompt using state computed by ``DSMassFunction``."""


class HierarchyQuestionPolicy(QuestionPolicy):
    """Use the established DS LCA-scoped clarification behavior."""

    name = "hierarchy"

    def create(self, engine, state, *, max_options):
        scope: str | None = None
        if len(state.confident_leaves) > 1:
            scope = engine.find_lowest_common_ancestor(
                [node for node, _ in state.confident_leaves]
            )
            question, options = engine.generate_clarification_question(
                state.mass, max_options=max_options
            )
            return ClarificationPrompt(question, tuple(options), scope)

        if state.confident_internal:
            selected_parent = engine.select_most_specific_parent(
                list(state.confident_internal)
            )
            scope = selected_parent[0]
            clarification = engine.ask_clarification(
                [(scope, state.belief.get(scope, 0.0))],
                state.belief,
                max_options=max_options,
            )
            if clarification:
                _, options = clarification[0]
                return ClarificationPrompt(
                    (
                        "It seems like you're looking for something related to "
                        f"{scope}. Could you clarify which specific thing you're "
                        "interested in?"
                    ),
                    tuple(options),
                    scope,
                )

        question, options = engine.generate_clarification_question(
            state.mass, max_options=max_options
        )
        return ClarificationPrompt(question, tuple(options), None)


class FlatQuestionPolicy(QuestionPolicy):
    """Ablation presenting globally highest-belief leaf intents."""

    name = "flat_top_k"

    def create(self, engine, state, *, max_options):
        options = tuple(
            node
            for node, _ in sorted(
                ((leaf, state.belief.get(leaf, 0.0)) for leaf in engine.leaves),
                key=lambda item: (-item[1], item[0]),
            )[:max_options]
        )
        return ClarificationPrompt(
            "Which of these intents best matches your request?",
            options,
            None,
        )


class HybridResolver:
    """Add strategy selection and telemetry without replacing the DS engine."""

    def __init__(
        self,
        *,
        engine: DSMassFunction,
        response_provider,
        question_policy: QuestionPolicy,
        combiner: MassCombiner,
        config: ResolutionConfig | None = None,
    ) -> None:
        self.engine = engine
        self.response_provider = response_provider
        self.question_policy = question_policy
        self.combiner = combiner
        self.config = config or ResolutionConfig()

    def resolve(
        self,
        query: str,
        *,
        initial_mass: Mapping[str, float] | None = None,
    ) -> ResolutionResult:
        """Resolve one query through the established DS decision operations."""
        self.engine.conversation_history.clear()
        self.engine.clear_belief_history()
        if initial_mass is None:
            current_mass = dict(self.engine.compute_mass_function(query))
        else:
            current_mass = dict(initial_mass)
            self.engine.conversation_history.append(f"User: {query}")
        starting_mass = dict(current_mass)
        turns: list[ResolutionTurn] = []

        for step in range(self.config.max_turns + 1):
            state = self._decision_state(current_mass)
            if self.engine.belief_tracker is not None:
                label = "Initial" if step == 0 else f"Turn {step}"
                self.engine.belief_tracker.record_belief(state.belief, label)

            if len(state.confident_leaves) == 1:
                intent, confidence = state.confident_leaves[0]
                return self._result(
                    query,
                    intent,
                    confidence,
                    "committed",
                    starting_mass,
                    self._initial_state(turns, state),
                    current_mass,
                    state.belief,
                    turns,
                )

            if step == self.config.max_turns:
                return self._result(
                    query,
                    None,
                    0.0,
                    "unresolved",
                    starting_mass,
                    self._initial_state(turns, state),
                    current_mass,
                    state.belief,
                    turns,
                    fallback_reason="turn_budget_exhausted",
                )

            prompt = self.question_policy.create(
                self.engine,
                state,
                max_options=self.config.max_options,
            )
            question = prompt.question
            provider_options = prompt.options
            if (
                self.config.option_rendering == "embedded"
                and prompt.options
                and getattr(self.response_provider, "expects_rendered_options", True)
            ):
                question = (
                    f"{question} Here are a few suggestions: ({list(prompt.options)})"
                )
                provider_options = ()
            self.engine.conversation_history.append(f"Chatbot: {question}")
            conversation_history = "\n".join(self.engine.conversation_history)
            response = self.response_provider(
                query,
                question,
                provider_options,
                conversation_history=conversation_history,
            )
            reply_mass = self.engine.compute_mass_function(response)
            mass_after, conflict, total_conflict = (
                self.engine.combine_mass_functions_with_diagnostics(
                    current_mass,
                    reply_mass,
                    strategy=self.combiner,
                )
            )
            belief_after = self.engine.compute_belief(mass_after)
            turns.append(
                ResolutionTurn(
                    index=step + 1,
                    question=question,
                    options=prompt.options,
                    provider_options=tuple(provider_options),
                    scope=prompt.scope,
                    conversation_history_before=conversation_history,
                    response=response,
                    reply_mass=dict(reply_mass),
                    conflict=conflict,
                    total_conflict=total_conflict,
                    mass_before=dict(current_mass),
                    mass_after=dict(mass_after),
                    belief_before=state.belief,
                    belief_after=belief_after,
                    confident_leaves_before=state.confident_leaves,
                    confident_internal_before=state.confident_internal,
                )
            )
            current_mass = dict(mass_after)

        raise AssertionError("Resolver loop terminated unexpectedly")

    def _decision_state(self, mass: Mapping[str, float]) -> DecisionState:
        current = dict(mass)
        confident_leaves, confident_internal, belief = (
            self.engine.evaluate_decision_cases(
                current,
                include_internal_thresholds=self.config.include_internal_thresholds,
            )
        )
        return DecisionState(
            current,
            belief,
            tuple(confident_leaves),
            tuple(confident_internal),
        )

    @staticmethod
    def _initial_state(
        turns: Sequence[ResolutionTurn], state: DecisionState
    ) -> DecisionState:
        """Return the original decision state even when the trace has updates."""
        if not turns:
            return state
        first = turns[0]
        return DecisionState(
            mass=dict(first.mass_before),
            belief=dict(first.belief_before),
            confident_leaves=first.confident_leaves_before,
            confident_internal=first.confident_internal_before,
        )

    @staticmethod
    def _result(
        query: str,
        predicted_intent: str | None,
        confidence: float,
        status: str,
        initial_mass: Mapping[str, float],
        initial_state: DecisionState,
        final_mass: Mapping[str, float],
        final_belief: Mapping[str, float],
        turns: Sequence[ResolutionTurn],
        fallback_reason: str | None = None,
    ) -> ResolutionResult:
        return ResolutionResult(
            query=query,
            predicted_intent=predicted_intent,
            confidence=float(confidence),
            status=status,
            fallback_reason=fallback_reason,
            initial_mass=dict(initial_mass),
            initial_belief=dict(initial_state.belief),
            initial_confident_leaves=tuple(initial_state.confident_leaves),
            initial_confident_internal=tuple(initial_state.confident_internal),
            final_mass=dict(final_mass),
            final_belief=dict(final_belief),
            turns=tuple(turns),
        )
