"""Test canonical and ablation hybrid combination rules."""

import numpy as np
import pytest

from src.experiments.hybrid_run import interaction_trace
from src.experiments.responders import FirstOptionResponder, ResponseEvent
from src.hybrid.combination import (
    UNCERTAINTY,
    DempsterCombiner,
    HCDCombiner,
    YagerCombiner,
)
from src.hybrid.resolver import (
    HierarchyQuestionPolicy,
    HybridResolver,
    ResolutionConfig,
)
from src.models.ds_mass_function import DSMassFunction


class ReplyEmbedder:
    def get_embedding(self, text):
        return np.asarray([1.0 if text == "cash reply" else 0.0])


class ReplyClassifier:
    def get_classes(self):
        return np.asarray(["cash", "transfer"])

    def predict_proba(self, embeddings):
        return np.asarray(
            [[0.9, 0.1] if row[0] == 1.0 else [0.5, 0.5] for row in embeddings]
        )


@pytest.fixture
def hierarchy():
    tree = {
        "root": ["payments", "cards"],
        "payments": ["cash", "transfer"],
        "cards": ["lost", "expired"],
        "cash": [],
        "transfer": [],
        "lost": [],
        "expired": [],
    }
    return DSMassFunction(
        {node: np.zeros(1) for node in tree},
        tree,
        ReplyClassifier(),
        custom_thresholds={
            "cash": 0.4,
            "transfer": 0.4,
            "lost": 1.0,
            "expired": 1.0,
        },
        enable_belief_tracking=False,
        embedder=ReplyEmbedder(),
    )


def test_hierarchy_propagates_belief_and_indexes_lattice(hierarchy):
    belief = hierarchy.compute_belief({"cash": 0.4, "transfer": 0.1, "lost": 0.5})

    assert belief["payments"] == pytest.approx(0.5)
    assert belief["root"] == pytest.approx(1.0)
    assert hierarchy.lowest_common_ancestor(("cash", "transfer")) == "payments"
    assert hierarchy.highest_common_descendant("root", "payments") == "payments"
    assert hierarchy.highest_common_descendant("cash", "lost") is None


def test_hcd_matches_flat_dempster_for_leaf_only_mass(hierarchy):
    left = {"cash": 0.7, "transfer": 0.3}
    right = {"cash": 0.4, "transfer": 0.6}

    hcd = HCDCombiner().combine(left, right, hierarchy)
    flat = DempsterCombiner().combine(left, right, hierarchy)

    assert hcd.conflict == pytest.approx(flat.conflict)
    assert hcd.mass == pytest.approx(flat.mass)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({"cash": 0.6, "transfer": 0.4}, {"cash": 0.25, "transfer": 0.75}),
        ({"cash": 1.0}, {"lost": 1.0}),
    ],
)
def test_hcd_strategy_is_exact_adapter_to_ds_engine(hierarchy, left, right):
    expected_mass, expected_conflict, expected_total = (
        hierarchy.combine_mass_functions_with_diagnostics(left, right)
    )
    outcome = HCDCombiner().combine(left, right, hierarchy)

    assert outcome.mass == pytest.approx(expected_mass)
    assert outcome.conflict == pytest.approx(expected_conflict)
    assert outcome.total_conflict is expected_total


def test_yager_retains_conflict_as_uncertainty(hierarchy):
    outcome = YagerCombiner().combine({"cash": 1.0}, {"lost": 1.0}, hierarchy)

    assert outcome.conflict == pytest.approx(1.0)
    assert outcome.mass == {UNCERTAINTY: pytest.approx(1.0)}
    assert hierarchy.compute_belief(outcome.mass)["cash"] == pytest.approx(0.0)


def test_embedded_options_remain_available_to_smoke_responder(hierarchy):
    resolver = HybridResolver(
        engine=hierarchy,
        response_provider=FirstOptionResponder(),
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(
            max_turns=1,
            include_internal_thresholds=False,
            option_rendering="embedded",
        ),
    )

    result = resolver.resolve("ambiguous", initial_mass={"cash": 0.5, "transfer": 0.5})

    assert result.turns[0].options
    assert result.turns[0].response == result.turns[0].options[0]


def test_hierarchy_policy_honours_configured_option_limit(hierarchy):
    hierarchy.hierarchy["payments"] = ["cash", "transfer", "third"]
    hierarchy.hierarchy["third"] = []
    hierarchy.custom_thresholds["third"] = 0.4
    resolver = HybridResolver(
        engine=hierarchy,
        response_provider=FirstOptionResponder(),
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(max_turns=1, max_options=2),
    )

    result = resolver.resolve(
        "ambiguous", initial_mass={"cash": 0.34, "transfer": 0.33, "third": 0.33}
    )

    assert len(result.turns[0].options) <= 2


def test_k1_evaluates_the_reply_before_stopping(hierarchy):
    resolver = HybridResolver(
        engine=hierarchy,
        response_provider=lambda query, question, options, **kwargs: "cash reply",
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(
            max_turns=1,
            include_internal_thresholds=False,
        ),
    )

    result = resolver.resolve("ambiguous", initial_mass={"cash": 0.5, "transfer": 0.5})

    assert result.status == "committed"
    assert result.predicted_intent == "cash"
    assert len(result.turns) == 1
    assert result.turns[0].scope == "payments"


def test_resolver_retains_a_complete_auditable_turn_trace(hierarchy):
    resolver = HybridResolver(
        engine=hierarchy,
        response_provider=lambda query, question, options, **kwargs: "cash reply",
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(max_turns=1, include_internal_thresholds=False),
    )

    result = resolver.resolve("ambiguous", initial_mass={"cash": 0.5, "transfer": 0.5})
    turn = result.turns[0]

    assert result.initial_mass == {"cash": 0.5, "transfer": 0.5}
    assert result.initial_belief == turn.belief_before
    assert result.initial_confident_leaves == turn.confident_leaves_before
    assert turn.question
    assert turn.options == ("cash", "transfer")
    assert turn.provider_options == ("cash", "transfer")
    assert turn.conversation_history_before.startswith("User: ambiguous\nChatbot:")
    assert turn.response == "cash reply"
    assert turn.reply_mass["cash"] == pytest.approx(0.9)
    assert turn.reply_mass["transfer"] == pytest.approx(0.1)
    assert turn.reply_mass["root"] == pytest.approx(0.0)
    assert turn.mass_before == {"cash": 0.5, "transfer": 0.5}
    assert turn.mass_after
    assert turn.belief_after
    assert {label for label, _ in turn.confident_leaves_before} == {"cash", "transfer"}
    assert turn.confident_internal_before == ()


def test_interaction_trace_persists_question_mass_and_response_provenance(hierarchy):
    resolver = HybridResolver(
        engine=hierarchy,
        response_provider=lambda query, question, options, **kwargs: "cash reply",
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(max_turns=1, include_internal_thresholds=False),
    )
    result = resolver.resolve("ambiguous", initial_mass={"cash": 0.5, "transfer": 0.5})
    event = ResponseEvent(
        cache_key="trace-test",
        cache_hit=True,
        model="test-model",
        text="cash reply",
        input_tokens=11,
        output_tokens=7,
        total_tokens=18,
        latency_ms=0.0,
        request_id="request-test",
    )

    trace = interaction_trace(result, [event])

    assert trace["schema_version"] == 2
    assert trace["initial_state"]["mass"] == {"cash": 0.5, "transfer": 0.5}
    assert trace["terminal_state"]["predicted_intent"] == "cash"
    recorded_turn = trace["turns"][0]
    assert recorded_turn["rendered_question"]
    assert recorded_turn["provider_options"] == ["cash", "transfer"]
    assert recorded_turn["conversation_history_before"].startswith("User: ambiguous")
    assert recorded_turn["raw_response"] == "cash reply"
    assert recorded_turn["reply_evidence_mode"] == "raw_response_to_ds_mass"
    assert recorded_turn["reply_mass"]["cash"] == pytest.approx(0.9)
    assert recorded_turn["mass_before"] == {"cash": 0.5, "transfer": 0.5}
    assert recorded_turn["response_event"]["cache_key"] == "trace-test"


def test_resolver_passes_accumulated_history_to_responder(hierarchy):
    histories = []

    def provider(query, question, options, *, conversation_history):
        del query, question, options
        histories.append(conversation_history)
        return "unclear" if len(histories) == 1 else "cash reply"

    resolver = HybridResolver(
        engine=hierarchy,
        response_provider=provider,
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(max_turns=2, include_internal_thresholds=False),
    )

    result = resolver.resolve("ambiguous", initial_mass={"cash": 0.5, "transfer": 0.5})

    assert result.predicted_intent == "cash"
    assert len(histories) == 2
    assert histories[0].startswith("User: ambiguous\nChatbot:")
    assert "User: unclear" in histories[1]


def test_unresolved_result_records_budget_fallback_reason(hierarchy):
    resolver = HybridResolver(
        engine=hierarchy,
        response_provider=lambda query, question, options, **kwargs: "unused",
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(max_turns=0, include_internal_thresholds=False),
    )

    result = resolver.resolve("ambiguous", initial_mass={"cash": 0.5, "transfer": 0.5})

    assert result.status == "unresolved"
    assert result.predicted_intent is None
    assert result.fallback_reason == "turn_budget_exhausted"


def test_k1_and_k5_budget_telemetry_are_distinguishable(hierarchy):
    def provider_factory():
        replies = iter(("unclear", "cash reply"))
        return lambda query, question, options, **kwargs: next(replies)

    k1 = HybridResolver(
        engine=hierarchy,
        response_provider=provider_factory(),
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(max_turns=1, include_internal_thresholds=False),
    )
    k5 = HybridResolver(
        engine=hierarchy,
        response_provider=provider_factory(),
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(max_turns=5, include_internal_thresholds=False),
    )

    k1_result = k1.resolve("ambiguous", initial_mass={"cash": 0.5, "transfer": 0.5})
    k5_result = k5.resolve("ambiguous", initial_mass={"cash": 0.5, "transfer": 0.5})

    assert len(k1_result.turns) == 1
    assert len(k5_result.turns) == 2


def test_repaired_case_two_uses_summed_non_root_parent_belief(hierarchy):
    hierarchy.custom_thresholds.update({"payments": 0.45, "cards": 0.8})
    resolver = HybridResolver(
        engine=hierarchy,
        response_provider=lambda query, question, options, **kwargs: "cash reply",
        question_policy=HierarchyQuestionPolicy(),
        combiner=HCDCombiner(),
        config=ResolutionConfig(max_turns=1, include_internal_thresholds=True),
    )

    result = resolver.resolve(
        "category clear, leaf unclear",
        initial_mass={"cash": 0.25, "transfer": 0.25, "lost": 0.25, "expired": 0.25},
    )

    assert result.turns[0].scope == "payments"
    assert set(result.turns[0].options) == {"cash", "transfer"}
    assert result.predicted_intent == "cash"


def test_original_recursive_path_can_reach_repaired_case_two(hierarchy):
    hierarchy.custom_thresholds.update({"payments": 0.45, "cards": 0.8})
    questions = []

    def reply(_conversation, question):
        questions.append(question)
        return "cash reply"

    hierarchy.customer_agent_callback = reply
    prediction = hierarchy.evaluate_with_clarifications(
        {"cash": 0.25, "transfer": 0.25, "lost": 0.25, "expired": 0.25},
        maximum_depth=2,
        include_internal_thresholds=True,
    )

    assert prediction[0] == "cash"
    assert "related to payments" in questions[0]
