"""ResilientLLM: retry the primary model with backoff, then try the fallback model once.

Only transient errors (timeout, rate limit, server error) are retried. A rejected request means
our configuration is wrong, so it is raised at once: retrying or falling back would fail the
same way. When every attempt fails, AllAttemptsFailed lists them all, and the gatekeeper
escalates the case. Sleep is injected so tests never wait.
"""

import dataclasses
import time

from underwriting.llm.errors import AllAttemptsFailed, Attempt, TransientLLMError


class ResilientLLM:
    def __init__(self, *, primary, fallback, attempts=3, base_delay=0.5, sleep=time.sleep):
        self.primary = primary
        self.fallback = fallback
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

        try:
            response = self.fallback(system, prompt)
        except TransientLLMError as error:
            failures.append(Attempt(_model_name(self.fallback, "fallback"), type(error).__name__))
            raise AllAttemptsFailed(failures) from error
        return dataclasses.replace(response, fallback_used=True)


def _model_name(client, default):
    """The client's model id, if it exposes one, for the attempt list and the message."""
    return getattr(client, "model", default)
