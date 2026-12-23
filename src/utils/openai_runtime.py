"""Shared OpenAI client and Chat Completions compatibility helpers."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

DEFAULT_MAX_RETRIES = 6
DEFAULT_TIMEOUT_SECONDS = 60.0
MIN_REASONING_TOKEN_BUDGET = 256

_FIXED_SAMPLING_REASONING_MODEL = re.compile(
    r"^gpt-(?:5|6)(?:\.\d+)?(?:-(?:mini|nano|pro|luna|sol|terra))?"
    r"(?:-\d{4}-\d{2}-\d{2})?$",
    flags=re.IGNORECASE,
)
_GPT_REASONING_NONE = re.compile(r"^gpt-(?:5|6)\.(\d+)(?:-|$)", flags=re.IGNORECASE)


def supports_temperature(model: str) -> bool:
    """Return whether the model accepts the Chat Completions temperature field."""
    return _FIXED_SAMPLING_REASONING_MODEL.fullmatch(model.strip()) is None


def chat_request_parameters(
    *,
    model: str,
    messages: Sequence[Mapping[str, str]],
    temperature: float | None,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    """Build model-compatible Chat Completions request parameters."""
    parameters: dict[str, Any] = {
        "model": model,
        "messages": [dict(message) for message in messages],
    }
    if supports_temperature(model):
        if temperature is not None:
            parameters["temperature"] = float(temperature)
        if max_output_tokens is not None:
            parameters["max_tokens"] = int(max_output_tokens)
        return parameters

    normalized_model = model.strip().lower()
    version_match = _GPT_REASONING_NONE.match(normalized_model)
    parameters["reasoning_effort"] = (
        "none"
        if normalized_model == "gpt-6-luna"
        or (version_match and int(version_match.group(1)) >= 4)
        else "minimal"
    )
    if max_output_tokens is not None:
        parameters["max_completion_tokens"] = max(
            int(max_output_tokens),
            MIN_REASONING_TOKEN_BUDGET,
        )
    return parameters


def chat_request_identity(
    *,
    model: str,
    temperature: float | None,
    max_output_tokens: int | None,
) -> dict[str, Any]:
    """Return the effective sampling controls used in cache and run identities."""
    parameters = chat_request_parameters(
        model=model,
        messages=(),
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    parameters.pop("messages")
    return parameters


def create_chat_completion(
    client: Any,
    *,
    model: str,
    messages: Sequence[Mapping[str, str]],
    temperature: float | None,
    max_output_tokens: int | None = None,
) -> Any:
    """Create one model-compatible Chat Completion."""
    return client.chat.completions.create(
        **chat_request_parameters(
            model=model,
            messages=messages,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    )


def create_openai_client(
    *,
    api_key: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    client_factory: Callable[..., Any] | None = None,
) -> Any:
    """Create a standard-endpoint OpenAI client with bounded automatic retries."""
    if client_factory is None:
        from openai import OpenAI

        client_factory = OpenAI
    return client_factory(
        api_key=api_key,
        max_retries=int(max_retries),
        timeout=float(timeout_seconds),
    )
