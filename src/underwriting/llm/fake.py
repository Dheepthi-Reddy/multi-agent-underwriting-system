"""Deterministic stand-ins for the model. For tests and the fault-injection demo only.

Each fake has the same shape as a real client: llm(system, prompt) -> LLMResponse.
Agents, the gatekeeper and the pipeline never import this module.
"""

from underwriting.llm.types import LLMResponse

_END = object()


def stub_llm(text, input_tokens=100, output_tokens=20, model="fake"):
    """An LLM that gives the same response to every call."""

    def llm(system, prompt):
        return LLMResponse(
            text=text, input_tokens=input_tokens, output_tokens=output_tokens, model=model
        )

    return llm


def scripted_llm(texts, model="fake"):
    """An LLM that gives one reply per call, in order, and fails loudly when it runs out."""
    replies = iter(texts)

    def llm(system, prompt):
        text = next(replies, _END)
        if text is _END:
            raise AssertionError(
                "scripted_llm ran out of replies: the code made more model calls than expected"
            )
        return LLMResponse(text=text, input_tokens=100, output_tokens=20, model=model)

    return llm


class FlakyLLM:
    """Raises `error` for the first `fail_times` calls, then answers with `then`."""

    def __init__(self, fail_times, error, then, model="fake-primary"):
        self.fail_times = fail_times
        self.error = error
        self.then = then
        self.model = model
        self.calls = 0

    def __call__(self, system, prompt):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error(f"simulated failure on call {self.calls}")
        return LLMResponse(text=self.then, input_tokens=100, output_tokens=20, model=self.model)


class RecordingLLM:
    """Gives the same reply to every call and keeps each system prompt and prompt it was sent."""

    def __init__(self, text, model="fake"):
        self.text = text
        self.model = model
        self.systems = []
        self.prompts = []

    def __call__(self, system, prompt):
        self.systems.append(system)
        self.prompts.append(prompt)
        return LLMResponse(text=self.text, input_tokens=100, output_tokens=20, model=self.model)


def exploding_llm(reason):
    """An LLM that must never be called: calling it fails the test with `reason`."""

    def llm(system, prompt):
        raise AssertionError(reason)

    return llm
