"""ResilientLLM: retry the primary model with backoff, then try the fallback model once, then
the last resort (another vendor) once, if one is configured. Attempts and backoff come from
config/models.toml [retry].

Only transient errors (timeout, rate limit, server error) are retried. A rejected request means
our configuration is wrong, so it is raised at once: retrying or falling back would fail the
same way. When every attempt fails, AllAttemptsFailed lists them all, and the gatekeeper
escalates the case. Sleep is injected so tests never wait.
"""

import dataclasses
import time

from underwriting.llm.errors import AllAttemptsFailed, Attempt, TransientLLMError


class ResilientLLM:
    def __init__(
        self, *, primary, fallback, attempts, base_delay, last_resort=None, sleep=time.sleep
    ):
        self.primary = primary
        self.fallback = fallback
        self.last_resort = last_resort
        self.attempts = attempts
        self.base_delay = base_delay
        self.sleep = sleep

    def __call__(self, system, prompt):
        failures = []
        for attempt in range(self.attempts):
            if attempt:
                self.sleep(self.base_delay * 2 ** (attempt - 1))
            try:
                return self.primary(system, prompt)
            except TransientLLMError as error:
                failures.append(Attempt(_model_name(self.primary, "primary"), type(error).__name__))

        backups = [(self.fallback, "fallback"), (self.last_resort, "last resort")]
        error = None
        for backup, label in [(llm, label) for llm, label in backups if llm is not None]:
            try:
                response = backup(system, prompt)
            except TransientLLMError as failed:
                failures.append(Attempt(_model_name(backup, label), type(failed).__name__))
                error = failed
            else:
                return dataclasses.replace(response, fallback_used=True)
        raise AllAttemptsFailed(failures) from error


def _model_name(client, default):
    """The client's model id, if it exposes one, for the attempt list and the message."""
    return getattr(client, "model", default)
