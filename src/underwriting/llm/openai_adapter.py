"""OpenAILLM: an OpenAI model, on OpenAI or on Azure OpenAI, behind the same
llm(system, prompt) -> LLMResponse shape.

Azure's v1 route takes the same SDK client and the same Responses API; it differs only in the
endpoint (base_url) and in routing by deployment name rather than model id.

The last resort, tried once after both Claude models fail, so an Anthropic-wide outage still
ends in a decision. Like AnthropicLLM: one request through the Responses API, the reply text
and usage back, every SDK error turned into one of ours. The SDK's own retries are off:
ResilientLLM owns retrying.
"""

import os

import openai

from underwriting.llm.errors import (
    InvalidLLMOutput,
    LLMRateLimited,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
)
from underwriting.llm.types import LLMResponse


class OpenAILLM:
    def __init__(self, model, *, client, max_tokens, effort, deployment=None):
        """`deployment` is the name Azure routes by; None sends the model id, as OpenAI needs."""
        self.model = model
        self.deployment = deployment
        self.client = client
        self.max_tokens = max_tokens
        self.effort = effort

    def __call__(self, system, prompt):
        response = self._send(system, prompt)
        if response.status == "incomplete":
            details = response.incomplete_details
            reason = details.reason if details is not None else "unknown"
            raise InvalidLLMOutput(f"reply incomplete: {reason} (max {self.max_tokens})")
        if response.status == "failed":
            raise LLMServerError(f"{self.model} failed to respond")
        texts, refused = [], False
        for item in response.output:
            if item.type != "message":  # reasoning items are not the reply
                continue
            for part in item.content:
                if part.type == "refusal":
                    refused = True
                elif part.type == "output_text":
                    texts.append(part.text)
        if refused:
            raise InvalidLLMOutput("the model refused to answer")
        return LLMResponse(
            text="".join(texts),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            # The configured id, not response.model: the API may name a dated snapshot, which
            # has no price in config/models.toml.
            model=self.model,
        )

    def _send(self, system, prompt):
        try:
            return self.client.responses.create(
                model=self.deployment or self.model,
                instructions=system,
                input=prompt,
                max_output_tokens=self.max_tokens,
                reasoning={"effort": self.effort},
                # Not a setting: the applicant's statement should not be kept by a second vendor.
                store=False,
            )
        # APITimeoutError is a kind of APIConnectionError, so it must be caught first.
        except openai.APITimeoutError as error:
            raise LLMTimeout(f"{self.model} timed out") from error
        except openai.APIConnectionError as error:
            raise LLMServerError(f"{self.model} connection failed") from error
        except openai.RateLimitError as error:
            raise LLMRateLimited(f"{self.model} 429: {error.message}") from error
        except openai.APIStatusError as error:
            status = f"{self.model} {error.status_code}: {error.message}"
            if error.status_code >= 500:
                raise LLMServerError(status) from error
            raise LLMRequestRejected(status) from error


def openai_client(*, timeout, api_key_env, base_url_env=None):
    """The real SDK client: the key, and for Azure the endpoint, from the variables config
    names; SDK retries off. Without an endpoint variable it calls api.openai.com."""
    base_url = os.environ[base_url_env] if base_url_env else None
    return openai.OpenAI(
        api_key=os.environ[api_key_env], base_url=base_url, max_retries=0, timeout=timeout
    )
