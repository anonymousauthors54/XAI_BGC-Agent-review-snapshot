"""Cached, measurable response providers for interactive experiments."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.utils.openai_runtime import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    chat_request_identity,
    create_chat_completion,
    create_openai_client,
)

from .intent_inventory import render_intent_inventory


@dataclass(frozen=True)
class ResponseEvent:
    """One simulated-user response and its API/cache provenance."""

    cache_key: str
    cache_hit: bool
    model: str
    text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    request_id: str | None


def take_events(provider: Any) -> tuple[ResponseEvent, ...]:
    """Return and clear per-row provider events to bound long-run memory.

    Runner telemetry is persisted row by row, so retaining every response
    object for a 38k-row dataset is unnecessary and can make TOPv2 runs grow
    substantially in memory.
    """
    events = getattr(provider, "events", None)
    if not isinstance(events, list):
        return tuple(events or ())
    snapshot = tuple(events)
    events.clear()
    return snapshot


@dataclass(frozen=True)
class ClarificationDecision:
    """Strict controller decision for the opt-in LLM clarification baseline."""

    action: str
    label: str | None
    question: str | None
    options: tuple[str, ...]
    raw_text: str


class ClarificationProtocolError(ValueError):
    """Raised when the controller does not return the required JSON contract."""


class FirstOptionResponder:
    """Deterministic mechanical responder used only for smoke tests."""

    name = "first_option_smoke"
    protocol_version = "first-option-smoke-v1"
    # Embedded rendering is for the human/LLM prompt.  This smoke responder
    # still needs the structured options so it can deterministically choose.
    expects_rendered_options = False

    def __call__(
        self,
        query: str,
        question: str,
        options: Sequence[str],
        *,
        conversation_history: str | None = None,
    ) -> str:
        del query, question, conversation_history
        return str(options[0]) if options else "please clarify"


class CachedOpenAIResponder:
    """Grounded simulated-user adapter with content-addressed caching.

    All interactive benchmark arms use this responder.  Intent descriptions
    ground the user's interpretation without exposing the row's gold label.
    """

    name = "openai_customer_agent"
    protocol_version = "customer-agent-v5-grounded-intents"
    expects_rendered_options = True

    def __init__(
        self,
        *,
        cache_root: str | Path,
        model: str,
        temperature: float,
        rate_limit_delay: float = 0.1,
        max_output_tokens: int = 256,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        label_descriptions: Mapping[str, str] | None = None,
        agent_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.model = model
        self.temperature = temperature
        self.rate_limit_delay = rate_limit_delay
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.label_descriptions = (
            None if label_descriptions is None else dict(label_descriptions)
        )
        self._agent_factory = agent_factory
        self._agent = None
        self.events: list[ResponseEvent] = []

    def __call__(
        self,
        query: str,
        question: str,
        options: Sequence[str],
        *,
        conversation_history: str | None = None,
    ) -> str:
        history = conversation_history or f"User: {query}"
        rendered = question
        if options:
            rendered = f"{question} Options: {', '.join(options)}"
        payload = {
            "protocol_version": self.protocol_version,
            "model": self.model,
            "request": chat_request_identity(
                model=self.model,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            ),
            "query": query,
            "conversation_history": history,
            "question": question,
            "options": list(options),
            "label_descriptions": self.label_descriptions,
        }
        cache_key = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        cache_path = (
            self.cache_root / self.model.replace("/", "--") / f"{cache_key}.json"
        )
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            event = ResponseEvent(
                cache_key=cache_key,
                cache_hit=True,
                model=self.model,
                text=str(cached["text"]),
                input_tokens=int(cached.get("input_tokens", 0)),
                output_tokens=int(cached.get("output_tokens", 0)),
                total_tokens=int(cached.get("total_tokens", 0)),
                latency_ms=0.0,
                request_id=cached.get("request_id"),
            )
        else:
            agent = self._get_agent()
            text = agent.generate_response(history, rendered)
            metadata = agent.last_metadata
            if metadata is None:
                raise RuntimeError("CustomerAgent returned no response metadata")
            event = ResponseEvent(
                cache_key=cache_key,
                cache_hit=False,
                model=self.model,
                text=text,
                input_tokens=metadata.input_tokens,
                output_tokens=metadata.output_tokens,
                total_tokens=metadata.total_tokens,
                latency_ms=metadata.latency_ms,
                request_id=metadata.request_id,
            )
            self._write_cache(cache_path, asdict(event))
        self.events.append(event)
        return event.text

    def _get_agent(self):
        if self._agent is None:
            if self._agent_factory is None:
                from src.agents.customer_agent import CustomerAgent

                self._agent_factory = CustomerAgent
            self._agent = self._agent_factory(
                model=self.model,
                temperature=self.temperature,
                rate_limit_delay=self.rate_limit_delay,
                max_output_tokens=self.max_output_tokens,
                max_retries=self.max_retries,
                timeout_seconds=self.timeout_seconds,
                intent_inventory=(
                    render_intent_inventory(
                        tuple(self.label_descriptions), self.label_descriptions
                    )
                    if self.label_descriptions is not None
                    else None
                ),
            )
        return self._agent

    @staticmethod
    def _write_cache(path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(value, stream, indent=2, sort_keys=True)
                stream.write("\n")
            Path(temporary_name).replace(path)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise


class CachedDirectIntentResponder:
    """Cached non-interactive LLM classifier used by direct B5 modes."""

    name = "openai_direct_intent"
    protocol_version = "direct-intent-v3-described"

    def __init__(
        self,
        *,
        cache_root: str | Path,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 32,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        label_descriptions: Mapping[str, str] | None = None,
        output_mode: str = "single",
        top_k: int = 3,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.label_descriptions = (
            None if label_descriptions is None else dict(label_descriptions)
        )
        self.output_mode = output_mode
        self.top_k = int(top_k)
        if self.output_mode not in {"single", "top_k"}:
            raise ValueError("output_mode must be 'single' or 'top_k'")
        if self.output_mode == "top_k" and self.top_k <= 0:
            raise ValueError("top_k must be positive")
        self._client_factory = client_factory
        self._client = None
        self.events: list[ResponseEvent] = []

    def __call__(self, query: str, labels: Sequence[str]) -> str:
        payload = {
            "protocol_version": self.protocol_version,
            "model": self.model,
            "request": chat_request_identity(
                model=self.model,
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
            ),
            "query": query,
            "labels": list(labels),
            "label_descriptions": self.label_descriptions,
            "output_mode": self.output_mode,
            "top_k": self.top_k,
        }
        cache_key = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        cache_path = (
            self.cache_root / self.model.replace("/", "--") / f"{cache_key}.json"
        )
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            event = ResponseEvent(
                cache_key=cache_key,
                cache_hit=True,
                model=self.model,
                text=str(cached["text"]),
                input_tokens=int(cached.get("input_tokens", 0)),
                output_tokens=int(cached.get("output_tokens", 0)),
                total_tokens=int(cached.get("total_tokens", 0)),
                latency_ms=0.0,
                request_id=cached.get("request_id"),
            )
        else:
            client = self._get_client()
            started = time.perf_counter()
            response = create_chat_completion(
                client,
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Classify the user query using the supplied intent inventory. "
                            "Use the descriptions as guidance, but return only registered "
                            "labels. "
                            + (
                                "Return exactly one label and no explanation."
                                if self.output_mode == "single"
                                else (
                                    f"Return exactly {self.top_k} distinct labels in "
                                    "descending likelihood as JSON with the exact shape "
                                    '{"labels":["label1", "label2", "label3"]}; '
                                    "return no explanation."
                                )
                            )
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Intent inventory:\n"
                            f"{render_intent_inventory(labels, self.label_descriptions)}\n\n"
                            f"Query: {query}\n\n"
                            + (
                                "Label:"
                                if self.output_mode == "single"
                                else "Ranked labels JSON:"
                            )
                        ),
                    },
                ],
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            usage = response.usage
            event = ResponseEvent(
                cache_key=cache_key,
                cache_hit=False,
                model=self.model,
                text=response.choices[0].message.content.strip(),
                input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                latency_ms=latency_ms,
                request_id=getattr(response, "id", None),
            )
            CachedOpenAIResponder._write_cache(cache_path, asdict(event))
        self.events.append(event)
        return event.text

    def _get_client(self):
        if self._client is None:
            if self._client_factory is None:
                from dotenv import load_dotenv

                load_dotenv(Path(__file__).resolve().parents[2] / ".env")
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key and self._client_factory is None:
                raise ValueError("OPENAI_API_KEY is not set in the repository .env")
            self._client = create_openai_client(
                api_key=api_key or "",
                max_retries=self.max_retries,
                timeout_seconds=self.timeout_seconds,
                client_factory=self._client_factory,
            )
        return self._client


class CachedOpenAIClarificationController:
    """Cached LLM that can commit or ask a bounded clarification question.

    This is separate from the canonical BGC resolver and direct B5. One strong
    model performs classification and question selection; the configured
    simulated customer remains a separate fixed responder.
    """

    name = "openai_clarification_controller"
    protocol_version = "b5-clarification-controller-v2-described"

    def __init__(
        self,
        *,
        cache_root: str | Path,
        model: str,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        label_descriptions: Mapping[str, str] | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.label_descriptions = (
            None if label_descriptions is None else dict(label_descriptions)
        )
        self._client_factory = client_factory
        self._client = None
        self.events: list[ResponseEvent] = []

    def __call__(
        self,
        query: str,
        labels: Sequence[str],
        *,
        conversation_history: str,
        turn_index: int,
        max_turns: int,
    ) -> ClarificationDecision:
        payload = {
            "protocol_version": self.protocol_version,
            "model": self.model,
            "request": chat_request_identity(
                model=self.model,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            ),
            "query": query,
            "labels": list(labels),
            "label_descriptions": self.label_descriptions,
            "conversation_history": conversation_history,
            "turn_index": int(turn_index),
            "max_turns": int(max_turns),
        }
        cache_key = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        cache_path = (
            self.cache_root / self.model.replace("/", "--") / f"{cache_key}.json"
        )
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            event = ResponseEvent(
                cache_key=cache_key,
                cache_hit=True,
                model=self.model,
                text=str(cached["text"]),
                input_tokens=int(cached.get("input_tokens", 0)),
                output_tokens=int(cached.get("output_tokens", 0)),
                total_tokens=int(cached.get("total_tokens", 0)),
                latency_ms=0.0,
                request_id=cached.get("request_id"),
            )
        else:
            client = self._get_client()
            started = time.perf_counter()
            response = create_chat_completion(
                client,
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an intent classifier and clarification questioner. "
                            "Commit when the dialogue clearly supports one registered "
                            "intent. Ask only when multiple registered intents remain "
                            "plausible and one useful question can distinguish them. "
                            "A clarification must be relevant, concise, non-repetitive, "
                            "and must not ask for irrelevant information. Abstain when no "
                            "registered intent fits or the dialogue cannot support a safe "
                            "commitment. Return JSON only with exactly these keys: action, "
                            "label, question, options. action must be commit, ask, or "
                            "abstain. For commit, label must be one supplied label and "
                            "the other fields must be null/empty. For ask, use a concise "
                            "question and exactly 2 or 3 short user-facing answer choices; "
                            "these choices need not be intent-label strings. For abstain, "
                            "all fields except action must be null/empty. Never invent labels."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Intent inventory:\n"
                            f"{render_intent_inventory(labels, self.label_descriptions)}\n\n"
                            f"Original query: {query}\n\n"
                            f"Dialogue so far:\n{conversation_history}\n\n"
                            f"Clarification turn: {turn_index} of at most {max_turns}\n"
                            "Return the JSON decision now."
                        ),
                    },
                ],
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            usage = response.usage
            event = ResponseEvent(
                cache_key=cache_key,
                cache_hit=False,
                model=self.model,
                text=response.choices[0].message.content.strip(),
                input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                latency_ms=latency_ms,
                request_id=getattr(response, "id", None),
            )
            CachedOpenAIResponder._write_cache(cache_path, asdict(event))
        self.events.append(event)
        return parse_clarification_decision(event.text, labels)

    def _get_client(self):
        if self._client is None:
            if self._client_factory is None:
                from dotenv import load_dotenv

                load_dotenv(Path(__file__).resolve().parents[2] / ".env")
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key and self._client_factory is None:
                raise ValueError("OPENAI_API_KEY is not set in the repository .env")
            self._client = create_openai_client(
                api_key=api_key or "",
                max_retries=self.max_retries,
                timeout_seconds=self.timeout_seconds,
                client_factory=self._client_factory,
            )
        return self._client


def parse_clarification_decision(
    text: str, labels: Sequence[str]
) -> ClarificationDecision:
    """Validate controller JSON before it can affect a benchmark row."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.removeprefix("```").removeprefix("json").strip()
        candidate = candidate.removesuffix("```").strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ClarificationProtocolError(
            "controller response is not valid JSON"
        ) from exc
    if not isinstance(value, dict):
        raise ClarificationProtocolError("controller response must be a JSON object")
    expected_keys = {"action", "label", "question", "options"}
    if set(value) != expected_keys:
        raise ClarificationProtocolError(
            "controller response must contain exactly action, label, question, options"
        )
    action = str(value.get("action", "")).strip().lower()
    if action not in {"commit", "ask", "abstain"}:
        raise ClarificationProtocolError(f"unknown controller action: {action!r}")
    label_value = value.get("label")
    label = None if label_value is None else str(label_value).strip()
    question_value = value.get("question")
    question = None if question_value is None else str(question_value).strip()
    raw_options = value.get("options") or []
    if not isinstance(raw_options, list):
        raise ClarificationProtocolError("controller options must be a JSON list")
    options = tuple(
        str(option).strip() for option in raw_options if str(option).strip()
    )
    label_set = {str(item) for item in labels}
    if action == "commit":
        if label not in label_set:
            raise ClarificationProtocolError(
                "commit label is not in the supplied inventory"
            )
        if question or options:
            raise ClarificationProtocolError("commit must not include question/options")
    elif action == "ask":
        if label is not None or not question or len(options) not in {2, 3}:
            raise ClarificationProtocolError(
                "ask requires a question, 2-3 options, and no commit label"
            )
    elif label is not None or question or options:
        raise ClarificationProtocolError(
            "abstain must not include label, question, or options"
        )
    return ClarificationDecision(action, label, question, options, text)
