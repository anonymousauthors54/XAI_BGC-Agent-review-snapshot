"""Natural-language rendering for Study 2 assistant responses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from src.utils.openai_runtime import create_chat_completion


class ResponseNaturalizer:
    """Rewrite deterministic assistant text without changing its decision content."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        temperature: float = 0.6,
        max_output_tokens: int = 400,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.last_error: str | None = None
        self.last_usage: dict[str, int] = {}

    def naturalize(
        self,
        text: str,
        response_type: str,
        *,
        context: Mapping[str, str] | None = None,
        options: Sequence[str] | None = None,
    ) -> str:
        """Return a natural rendering, or the deterministic input after API failure."""
        if not text:
            return text
        self.last_error = None
        self.last_usage = {}
        try:
            if response_type == "clarification":
                return self._naturalize_clarification(text, tuple(options or ()))
            return self._naturalize_text(text, response_type, context)
        except Exception as exc:  # noqa: BLE001 - presentation fallback is fail-open
            self.last_error = f"{type(exc).__name__}: {exc}"
            return text

    def _naturalize_clarification(
        self,
        text: str,
        options: tuple[str, ...],
    ) -> str:
        if not options:
            result = self._complete(
                system_prompt=(
                    "You are a friendly customer service assistant. Rewrite the "
                    "message in a warm, natural tone and ask the user to provide "
                    "more detail or rephrase. Use one or two short sentences and "
                    "do not add a list."
                ),
                user_prompt=f"Original message: {text}\n\nRewrite:",
                max_output_tokens=80,
            )
            return result or text

        options_xml = "<readonly>" + ", ".join(options) + "</readonly>"
        intro = self._complete(
            system_prompt=(
                "Write one short, friendly sentence asking the user to clarify "
                "which option applies. Intent names inside <readonly> tags are "
                "system-controlled: do not reproduce or paraphrase them. End the "
                "sentence with a colon."
            ),
            user_prompt=(
                f"Intents: {options_xml}\n"
                "Return only the lead-in sentence. Do not include an intent name."
            ),
            max_output_tokens=60,
        )
        if not intro or any(
            self._normalise(option) in self._normalise(intro) for option in options
        ):
            intro = "Could you clarify which option best matches your request"
        intro = intro.rstrip().rstrip(":").rstrip("?.,") + ":"
        rendered_options = "\n" + "\n".join(
            f"  • {option.replace('_', ' ')}" for option in options
        )
        return (
            intro
            + rendered_options
            + "\n\nYou can also reply in your own words if none of these options fit."
        )

    def _naturalize_text(
        self,
        text: str,
        response_type: str,
        context: Mapping[str, str] | None,
    ) -> str:
        if response_type == "prediction":
            system_prompt = (
                "Rewrite final predictions in a warm, natural tone. Preserve the "
                "intent label exactly and keep the response short."
            )
        else:
            system_prompt = (
                "Rewrite explanations in a warm, conversational first-person voice. "
                "Preserve all intent labels and candidate names exactly. Preserve "
                "the facts and do not add technical jargon or numbers."
            )
        context_lines = [
            f"- {key}: {value}" for key, value in (context or {}).items() if value
        ]
        context_text = "\n".join(context_lines) if context_lines else "(none)"
        result = self._complete(
            system_prompt=system_prompt,
            user_prompt=(
                "Rewrite this response for a human user while retaining its factual "
                f"content and formatting.\n\nContext:\n{context_text}\n\n"
                f"Original response:\n{text}\n\nReturn only the rewritten response."
            ),
            max_output_tokens=self.max_output_tokens,
        )
        return result or text

    def _complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int,
    ) -> str:
        completion = create_chat_completion(
            self.client,
            model=self.model,
            messages=(
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ),
            temperature=self.temperature,
            max_output_tokens=max_output_tokens,
        )
        if not completion or not completion.choices:
            return ""
        usage = completion.usage
        self.last_usage = {
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }
        return (completion.choices[0].message.content or "").strip()

    @staticmethod
    def _normalise(value: str) -> str:
        return " ".join(value.lower().replace("_", " ").split())
