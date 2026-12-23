"""Test protected-option response naturalization guards."""

from types import SimpleNamespace

from src.agents.response_naturalizer import ResponseNaturalizer


class FakeCompletions:
    def __init__(self, content: str = "Could you clarify:") -> None:
        self.content = content
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(
                prompt_tokens=12,
                completion_tokens=4,
                total_tokens=16,
            ),
        )


def fake_client(content: str = "Could you clarify:"):
    completions = FakeCompletions(content)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_clarification_keeps_options_outside_generated_text() -> None:
    client, completions = fake_client()
    naturalizer = ResponseNaturalizer(
        client=client,
        model="gpt-5-nano",
    )

    result = naturalizer.naturalize(
        "Please clarify",
        "clarification",
        options=("card_arrival", "card_expiry"),
    )

    assert result == (
        "Could you clarify:\n"
        "  • card arrival\n"
        "  • card expiry\n\n"
        "You can also reply in your own words if none of these options fit."
    )
    request = completions.requests[0]
    assert "temperature" not in request
    assert request["reasoning_effort"] == "minimal"
    assert naturalizer.last_usage == {
        "input_tokens": 12,
        "output_tokens": 4,
        "total_tokens": 16,
    }


def test_api_failure_returns_deterministic_input() -> None:
    class FailingCompletions:
        @staticmethod
        def create(**kwargs):
            del kwargs
            raise RuntimeError("unavailable")

    client = SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))
    naturalizer = ResponseNaturalizer(client=client, model="gpt-5-nano")

    assert naturalizer.naturalize("Original", "prediction") == "Original"
    assert naturalizer.last_error == "RuntimeError: unavailable"


def test_generated_clarification_cannot_repeat_protected_options() -> None:
    client, _ = fake_client("Is this card_arrival, card_activation, or card_expiry?:")
    naturalizer = ResponseNaturalizer(client=client, model="gpt-5-nano")

    result = naturalizer.naturalize(
        "Please clarify",
        "clarification",
        options=("card_arrival", "card_activation", "card_expiry"),
    )

    assert result.startswith(
        "Could you clarify which option best matches your request:\n"
    )
    assert result.count("card arrival") == 1


def test_generated_clarification_has_one_terminal_colon() -> None:
    client, _ = fake_client("Could you clarify which option applies?:")
    naturalizer = ResponseNaturalizer(client=client, model="gpt-4o-mini")

    result = naturalizer.naturalize(
        "Please clarify",
        "clarification",
        options=("weather", "alarm"),
    )

    assert result.startswith("Could you clarify which option applies:\n")
