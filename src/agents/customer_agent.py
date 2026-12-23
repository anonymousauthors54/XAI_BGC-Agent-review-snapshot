"""Customer agent for simulating realistic user interactions."""

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from src.utils.openai_runtime import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    create_chat_completion,
    create_openai_client,
)

logger = logging.getLogger(__name__)

# Load the repository-local file regardless of the caller's working directory.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)


@dataclass(frozen=True)
class ResponseMetadata:
    """Non-secret API telemetry for one simulated-user response."""

    request_id: str | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float


class CustomerAgent:
    """Simulates realistic customer responses using OpenAI API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4.1-nano-2025-04-14",
        rate_limit_delay: float = 0.1,
        temperature: float = 0.01,
        max_output_tokens: int = 256,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        intent_inventory: str | None = None,
        client_factory=None,
    ):
        """Initialize customer agent.

        Args:
            api_key: OpenAI API key (reads from env if not provided)
            model: Model name to use
            rate_limit_delay: Delay between API calls in seconds
            temperature: Temperature for generation
            max_output_tokens: Maximum response budget, including reasoning tokens
            max_retries: SDK retries for rate limits and transient failures
            timeout_seconds: Per-request timeout
            intent_inventory: Optional label-and-description inventory used to
                ground the simulated user's interpretation
            client_factory: Optional client factory for tests or alternate transports
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY in .env file "
                "or pass it to the constructor."
            )

        self.client = create_openai_client(
            api_key=self.api_key,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            client_factory=client_factory,
        )
        self.model = model
        self.rate_limit_delay = rate_limit_delay
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.intent_inventory = intent_inventory
        self.last_metadata: ResponseMetadata | None = None

        logger.info(f"Initialized CustomerAgent with model: {model}")

    def generate_response(
        self, conversation_history: str, chatbot_question: str
    ) -> str:
        """Generate a realistic customer response.

        Args:
            conversation_history: Full conversation history so far
            chatbot_question: Current question from the chatbot

        Returns:
            Generated customer response
        """
        inventory_section = (
            self.intent_inventory
            if self.intent_inventory
            else "No intent inventory was supplied."
        )
        system_prompt = f"""
You are playing the role of a real human user chatting with a support chatbot.

This is your conversation so far:
{conversation_history}

The support system recognises the following possible intents. Use these
definitions to understand the meaning of the original query, but do not treat
any one definition as a hidden gold answer:
{inventory_section}

Now the chatbot is trying to understand your intent. It may ask you to choose 
between two or three possible options, or clarify your issue.

Respond like a real person would. Sometimes people are clear and direct and may 
choose an option they find reasonable, sometimes they're informal or unsure. 
Use your own words.

Stay anchored to the original query and the meaning you intend. Answer the
chatbot's clarification from that interpretation. Do not invent a different
scenario, add facts that the query does not support, or choose an option merely
because it is listed. If the original query is genuinely ambiguous, say so in
ordinary user language.

It's okay to be casual, make typos, or ramble a bit sometimes. Vary your 
behavior the way real users do.

Do not keep repeating the same question again and again. Behave like a user 
who wants to make the chatbot understand their query.

If the chatbot responds with something completely irrelevant to your question, 
inform it so.
"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": chatbot_question},
        ]

        try:
            # Rate limiting
            time.sleep(self.rate_limit_delay)

            started = time.perf_counter()
            response = create_chat_completion(
                self.client,
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0

            response_text = (response.choices[0].message.content or "").strip()
            if not response_text:
                raise RuntimeError("OpenAI returned an empty simulated-user response")
            usage = response.usage
            self.last_metadata = ResponseMetadata(
                request_id=getattr(response, "id", None),
                input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                latency_ms=latency_ms,
            )
            logger.debug(f"Generated response: {response_text}")
            return response_text

        except Exception as e:
            logger.error(f"Error generating customer response: {e}")
            raise

    def __call__(self, conversation_history: str, chatbot_question: str) -> str:
        """Make the agent callable.

        Args:
            conversation_history: Full conversation history
            chatbot_question: Current chatbot question

        Returns:
            Generated response
        """
        return self.generate_response(conversation_history, chatbot_question)


def customer_agent(
    conversation_history: str, chatbot_question: str, api_key: str | None = None
) -> str:
    """Convenience function for backward compatibility.

    Args:
        conversation_history: Full conversation history
        chatbot_question: Current chatbot question
        api_key: Optional API key

    Returns:
        Generated customer response
    """
    agent = CustomerAgent(api_key=api_key)
    return agent.generate_response(conversation_history, chatbot_question)
