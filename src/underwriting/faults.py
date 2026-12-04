"""Simulated timeouts for the failure drill: a model that never answers in time.

The fault replaces the model beneath the tracer and beneath ResilientLLM, where a real
timeout would happen, so the retries, backoff, fallback, tracing and escalation all run for
real. Nothing is sent to the API for a model that is timing out.
"""

from underwriting.llm import LLMTimeout


class TimingOut:
    """Stands in for `client`: same .model, but every call times out."""

    def __init__(self, client):
        self.model = getattr(client, "model", None)

    def __call__(self, system, prompt):
        raise LLMTimeout(f"simulated timeout ({self.model})")


def inject_timeouts(mode):
    """A wrap(client, fallback=...) for llm_for. Mode "primary" times out the primary only,
    so the fallback recovers; "all" times out the fallback too, so the case escalates;
    None changes nothing."""

    def inject(client, *, fallback):
        if mode == "all" or (mode == "primary" and not fallback):
            return TimingOut(client)
        return client

    return inject
