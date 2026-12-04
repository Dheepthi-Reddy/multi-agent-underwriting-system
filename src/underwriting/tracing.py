"""Tracing: how the system behaved on a case. One span per LLM attempt, one roll-up per agent."""


def mask_identifiers(text):
    raise NotImplementedError
