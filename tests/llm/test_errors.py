import pytest

from underwriting.llm import (
    AllAttemptsFailed,
    Attempt,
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
    {"id": "all-attempts-failed-is-not-retried", "error": AllAttemptsFailed, "transient": False},
]

# The Part 5 path: three timeouts on the primary model, then the fallback fails too.
FOUR_FAILED_ATTEMPTS = [
    Attempt(model="primary-model", error_type="LLMTimeout"),
    Attempt(model="primary-model", error_type="LLMTimeout"),
    Attempt(model="primary-model", error_type="LLMTimeout"),
    Attempt(model="fallback-model", error_type="LLMServerError"),
]


# ---------- retry classification ----------


@pytest.mark.parametrize("case", RETRY_POLICY, ids=lambda c: c["id"])
def test_llm_error_retry_classification_matches_policy(case):
    assert issubclass(case["error"], TransientLLMError) is case["transient"]


# ---------- AllAttemptsFailed ----------


def test_all_attempts_failed_keeps_every_attempt():
    assert AllAttemptsFailed(FOUR_FAILED_ATTEMPTS).attempts == FOUR_FAILED_ATTEMPTS


def test_all_attempts_failed_later_change_to_callers_list_leaves_attempts_unchanged():
    callers_list = list(FOUR_FAILED_ATTEMPTS)
    error = AllAttemptsFailed(callers_list)

    callers_list.append(Attempt(model="primary-model", error_type="LLMTimeout"))

    assert len(error.attempts) == 4


def test_all_attempts_failed_message_counts_attempts_per_model():
    expected = "failed after 4 attempts (3 on primary-model, 1 on fallback-model)"

    assert str(AllAttemptsFailed(FOUR_FAILED_ATTEMPTS)) == expected
