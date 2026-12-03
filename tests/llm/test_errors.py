import pytest

from underwriting.llm import (
    InvalidLLMOutput,
    LLMRateLimited,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
    TransientLLMError,
)

# Retry code catches TransientLLMError only, so this table is the retry policy.
RETRY_POLICY = [
    {"id": "timeout-is-retried", "error": LLMTimeout, "transient": True},
    {"id": "rate-limit-is-retried", "error": LLMRateLimited, "transient": True},
    {"id": "server-error-is-retried", "error": LLMServerError, "transient": True},
    {"id": "rejected-request-is-not-retried", "error": LLMRequestRejected, "transient": False},
    {"id": "invalid-output-is-not-retried", "error": InvalidLLMOutput, "transient": False},
]


@pytest.mark.parametrize("case", RETRY_POLICY, ids=lambda c: c["id"])
def test_llm_error_retry_classification_matches_policy(case):
    assert issubclass(case["error"], TransientLLMError) is case["transient"]
