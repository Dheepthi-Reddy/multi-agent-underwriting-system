"""ResilientLLM: retry the primary model with backoff, then try the fallback model once."""


class ResilientLLM:
    def __init__(self, *, primary, fallback, attempts=3, base_delay=0.5, sleep=None):
        raise NotImplementedError
