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
