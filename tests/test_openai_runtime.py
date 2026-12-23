"""Test OpenAI runtime configuration without making network calls."""

from types import SimpleNamespace

from src.utils.openai_runtime import (
    chat_request_parameters,
    create_openai_client,
    supports_temperature,
)


def test_gpt41_nano_keeps_temperature_and_max_tokens() -> None:
    parameters = chat_request_parameters(
        model="gpt-4.1-nano-2025-04-14",
        messages=({"role": "user", "content": "hello"},),
        temperature=0.0,
        max_output_tokens=80,
    )

    assert supports_temperature("gpt-4.1-nano") is True
    assert parameters["temperature"] == 0.0
    assert parameters["max_tokens"] == 80
    assert "reasoning_effort" not in parameters


def test_gpt5_nano_uses_reasoning_controls() -> None:
    parameters = chat_request_parameters(
        model="gpt-5-nano-2025-08-07",
        messages=({"role": "user", "content": "hello"},),
        temperature=0.0,
        max_output_tokens=80,
    )

    assert supports_temperature("gpt-5-nano") is False
    assert "temperature" not in parameters
    assert "max_tokens" not in parameters
    assert parameters["reasoning_effort"] == "minimal"
    assert parameters["max_completion_tokens"] == 256


def test_versioned_gpt54_nano_uses_reasoning_controls() -> None:
    parameters = chat_request_parameters(
        model="gpt-5.4-nano-2026-03-17",
        messages=({"role": "user", "content": "hello"},),
        temperature=0.0,
        max_output_tokens=80,
    )

    assert supports_temperature("gpt-5.4-nano") is False
    assert "temperature" not in parameters
    assert "max_tokens" not in parameters
    assert parameters["reasoning_effort"] == "none"
    assert parameters["max_completion_tokens"] == 256


def test_gpt6_luna_uses_reasoning_controls() -> None:
    parameters = chat_request_parameters(
        model="gpt-6-luna",
        messages=({"role": "user", "content": "hello"},),
        temperature=0.01,
        max_output_tokens=256,
    )

    assert supports_temperature("gpt-6-luna") is False
    assert "temperature" not in parameters
    assert "max_tokens" not in parameters
    assert parameters["reasoning_effort"] == "none"
    assert parameters["max_completion_tokens"] == 256


def test_openai_client_has_bounded_retry_and_timeout_configuration() -> None:
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    create_openai_client(
        api_key="test-key",
        max_retries=4,
        timeout_seconds=45,
        client_factory=factory,
    )

    assert captured == {
        "api_key": "test-key",
        "max_retries": 4,
        "timeout": 45.0,
    }
