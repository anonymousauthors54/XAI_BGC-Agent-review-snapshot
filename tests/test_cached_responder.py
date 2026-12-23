"""Test cached simulated-user calls and history-sensitive cache keys."""

from types import SimpleNamespace
from typing import ClassVar

from src.experiments.responders import (
    CachedDirectIntentResponder,
    CachedOpenAIClarificationController,
    CachedOpenAIResponder,
    ClarificationProtocolError,
    parse_clarification_decision,
    take_events,
)


class FakeAgent:
    calls = 0
    histories: ClassVar[list[str]] = []

    def __init__(self, **kwargs):
        del kwargs
        self.last_metadata = None

    def generate_response(self, history, question):
        del question
        type(self).calls += 1
        type(self).histories.append(history)
        self.last_metadata = SimpleNamespace(
            input_tokens=10,
            output_tokens=2,
            total_tokens=12,
            latency_ms=3.5,
            request_id="request-1",
        )
        return "Option A"


def test_openai_responses_are_cached_with_telemetry(tmp_path):
    FakeAgent.calls = 0
    FakeAgent.histories = []
    responder = CachedOpenAIResponder(
        cache_root=tmp_path,
        model="test-model",
        temperature=0.0,
        agent_factory=FakeAgent,
    )
    assert responder.protocol_version == "customer-agent-v5-grounded-intents"

    first = responder("query", "question", ("Option A", "Option B"))
    second = responder("query", "question", ("Option A", "Option B"))

    assert first == second == "Option A"
    assert FakeAgent.calls == 1
    assert responder.events[0].cache_hit is False
    assert responder.events[0].total_tokens == 12
    assert responder.events[1].cache_hit is True
    assert responder.events[1].latency_ms == 0.0

    events = take_events(responder)
    assert len(events) == 2
    assert responder.events == []


def test_gpt5_cache_identity_uses_effective_controls(tmp_path):
    FakeAgent.calls = 0
    FakeAgent.histories = []
    first = CachedOpenAIResponder(
        cache_root=tmp_path,
        model="gpt-5-nano",
        temperature=0.0,
        agent_factory=FakeAgent,
    )
    second = CachedOpenAIResponder(
        cache_root=tmp_path,
        model="gpt-5-nano",
        temperature=0.9,
        agent_factory=FakeAgent,
    )

    first("query", "question", ("Option A", "Option B"))
    second("query", "question", ("Option A", "Option B"))

    assert FakeAgent.calls == 1
    assert second.events[0].cache_hit is True


def test_direct_b5_prompt_includes_descriptions_and_top3_contract(tmp_path):
    calls = []

    class FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    calls.append(kwargs)
                    return SimpleNamespace(
                        id="direct-1",
                        usage=SimpleNamespace(
                            prompt_tokens=11,
                            completion_tokens=7,
                            total_tokens=18,
                        ),
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content=(
                                        '{"labels":["intent_a","intent_b","intent_c"]}'
                                    )
                                )
                            )
                        ],
                    )

    responder = CachedDirectIntentResponder(
        cache_root=tmp_path,
        model="test-direct",
        output_mode="top_k",
        top_k=3,
        label_descriptions={
            "intent_a": "first intent",
            "intent_b": "second intent",
            "intent_c": "third intent",
        },
        client_factory=lambda **kwargs: FakeClient(),
    )
    result = responder("query", ("intent_a", "intent_b", "intent_c"))

    assert result.startswith('{"labels"')
    assert len(calls) == 1
    system_prompt = calls[0]["messages"][0]["content"]
    user_prompt = calls[0]["messages"][1]["content"]
    assert "exactly 3 distinct labels" in system_prompt
    assert "intent_a: first intent" in user_prompt
    assert "intent_c: third intent" in user_prompt


def test_history_is_sent_and_separates_cache_entries(tmp_path):
    FakeAgent.calls = 0
    FakeAgent.histories = []
    responder = CachedOpenAIResponder(
        cache_root=tmp_path,
        model="test-model",
        temperature=0.0,
        agent_factory=FakeAgent,
    )

    responder(
        "query",
        "question",
        ("Option A", "Option B"),
        conversation_history="User: query\nChatbot: first question",
    )
    responder(
        "query",
        "question",
        ("Option A", "Option B"),
        conversation_history="User: query\nChatbot: second question",
    )

    assert FakeAgent.calls == 2
    assert FakeAgent.histories == [
        "User: query\nChatbot: first question",
        "User: query\nChatbot: second question",
    ]
    assert all(not event.cache_hit for event in responder.events)


def test_grounded_responder_passes_intent_inventory_to_customer_agent(tmp_path):
    captured = {}

    class GroundedFakeAgent(FakeAgent):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            super().__init__(**kwargs)

    responder = CachedOpenAIResponder(
        cache_root=tmp_path,
        model="test-model",
        temperature=0.0,
        label_descriptions={"intent_a": "A payment request."},
        agent_factory=GroundedFakeAgent,
    )

    responder("query", "question", ("intent_a",))

    assert "intent_a: A payment request." in captured["intent_inventory"]


def test_clarification_decision_contract_is_strict():
    decision = parse_clarification_decision(
        '{"action":"commit","label":"intent_a","question":null,"options":[]}',
        ("intent_a", "intent_b"),
    )
    assert decision.action == "commit"
    assert decision.label == "intent_a"
    question = parse_clarification_decision(
        '{"action":"ask","label":null,"question":"Which service?",'
        '"options":["a transfer","a card"]}',
        ("intent_a", "intent_b"),
    )
    assert question.action == "ask"
    assert question.options == ("a transfer", "a card")

    try:
        parse_clarification_decision(
            '{"action":"commit","label":"not_an_intent","question":null,"options":[]}',
            ("intent_a", "intent_b"),
        )
    except ClarificationProtocolError:
        pass
    else:
        raise AssertionError("unknown labels must be rejected")


def test_clarification_controller_cache_includes_history(tmp_path):
    calls = []

    class FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    calls.append(kwargs)
                    return SimpleNamespace(
                        id="controller-1",
                        usage=SimpleNamespace(
                            prompt_tokens=11,
                            completion_tokens=7,
                            total_tokens=18,
                        ),
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content=(
                                        '{"action":"commit","label":"intent_a",'
                                        '"question":null,"options":[]}'
                                    )
                                )
                            )
                        ],
                    )

    controller = CachedOpenAIClarificationController(
        cache_root=tmp_path,
        model="test-controller",
        client_factory=lambda **kwargs: FakeClient(),
    )
    kwargs = {
        "query": "query",
        "labels": ("intent_a", "intent_b"),
        "turn_index": 0,
        "max_turns": 1,
    }
    controller(
        **kwargs,
        conversation_history="User: query",
    )
    controller(
        **kwargs,
        conversation_history="User: query",
    )
    controller(
        **kwargs,
        conversation_history="User: query\nChatbot: another question",
    )
    assert len(calls) == 2
    assert controller.events[1].cache_hit is True
    assert controller.events[2].cache_hit is False
