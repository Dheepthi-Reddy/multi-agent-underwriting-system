"""AnthropicLLM: the Claude API behind the llm(system, prompt) -> LLMResponse shape.

Agents never see the SDK. This adapter sends one request, returns the reply text and usage,
and turns every SDK error into one of ours so ResilientLLM knows what to retry. The SDK's own
retries are off (see anthropic_client): ResilientLLM owns retrying and the fallback.
"""

import os

import anthropic

from underwriting.llm.errors import (
    InvalidLLMOutput,
    LLMRateLimited,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
)
from underwriting.llm.types import LLMResponse


class AnthropicLLM:
    def __init__(self, model, *, client, max_tokens, effort, thinking=None):
        """max_tokens and effort come from config/models.toml. `thinking` is sent only when
        set: {"type": "between_tools"} turns it off on Sonnet 5.5; Opus 5.5 cannot turn it off,
        so leave it unset there."""
        self.model = model
        self.client = client
        self.max_tokens = max_tokens
        self.effort = effort
        self.thinking = thinking

    def __call__(self, system, prompt):
        message = self._send(system, prompt)
        if message.stop_reason == "max_tokens":
            raise InvalidLLMOutput(f"reply cut off at max_tokens ({self.max_tokens})")
        if message.stop_reason == "refusal":
            raise InvalidLLMOutput("the model refused to answer")
        return LLMResponse(
            text="".join(block.text for block in message.content if block.type == "text"),
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            model=message.model,
        )

    def _send(self, system, prompt):
        request = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": self.effort},
        }
        if self.thinking is not None:
            request["thinking"] = self.thinking
        try:
            return self.client.messages.create(**request)
        # APITimeoutError is a kind of APIConnectionError, so it must be caught first.
        except anthropic.APITimeoutError as error:
            raise LLMTimeout(f"{self.model} timed out") from error
        except anthropic.APIConnectionError as error:
            raise LLMServerError(f"{self.model} connection failed") from error
        except anthropic.RateLimitError as error:
            raise LLMRateLimited(f"{self.model} 429: {error.message}") from error
        except anthropic.APIStatusError as error:
            status = f"{self.model} {error.status_code}: {error.message}"
            if error.status_code >= 500:
                raise LLMServerError(status) from error
            raise LLMRequestRejected(status) from error


def anthropic_client(*, timeout, api_key_env):
    """The real SDK client: the key from the variable config names, SDK retries off."""
    return anthropic.Anthropic(api_key=os.environ[api_key_env], max_retries=0, timeout=timeout)
