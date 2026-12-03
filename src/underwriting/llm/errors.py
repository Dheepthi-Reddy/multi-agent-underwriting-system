from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Attempt:
    """One failed model call: which model was called and which error it raised."""

    model: str
    error_type: str


class LLMError(Exception):
    """Base class for every error raised by the model layer."""


class TransientLLMError(LLMError):
    """A failure that may succeed if the same call is tried again. Only these are retried."""


class LLMTimeout(TransientLLMError):
    """The model did not answer within the timeout."""


class LLMRateLimited(TransientLLMError):
    """The provider refused the call because of a rate limit (429)."""


class LLMServerError(TransientLLMError):
    """The provider or the connection failed (5xx, 529 overloaded, network error)."""


class LLMRequestRejected(LLMError):
    """The provider rejected the request itself (400, 401, 403, 404): our configuration is wrong."""


class InvalidLLMOutput(LLMError):
    """The reply was not valid JSON or did not match the expected shape."""


class AllAttemptsFailed(LLMError):
    """Every attempt on every model failed. Not transient: the case is escalated to a human."""

    def __init__(self, attempts: list[Attempt]) -> None:
        self.attempts = list(attempts)
        super().__init__(_summarise(self.attempts))


def _summarise(attempts: list[Attempt]) -> str:
    """For example: 'failed after 4 attempts (3 on primary-model, 1 on fallback-model)'."""
    per_model = Counter(attempt.model for attempt in attempts)
    counts = ", ".join(f"{count} on {model}" for model, count in per_model.items())
    return f"failed after {len(attempts)} attempts ({counts})"
