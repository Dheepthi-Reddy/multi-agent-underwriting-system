"""ResilientLLM: retry the primary with backoff, then one fallback attempt, then give up loudly.

Every path uses fakes and a spy for sleep, so nothing waits and nothing calls the API.
"""

import pytest

from underwriting.llm import (
    AllAttemptsFailed,
    LLMRateLimited,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
)
from underwriting.llm.fake import FlakyLLM, exploding_llm
from underwriting.llm.resilient import ResilientLLM

ALWAYS = 99  # fail_times for a model that never recovers
NO_FALLBACK = "fallback must not be called"


def _primary(fail_times, error=LLMTimeout):
    return FlakyLLM(fail_times=fail_times, error=error, then="{}", model="fake-primary")


def _fallback(fail_times=0):
    return FlakyLLM(fail_times=fail_times, error=LLMTimeout, then="{}", model="fake-fallback")


def _resilient(primary, fallback, delays=None, **options):
    sleep = delays.append if delays is not None else (lambda seconds: None)
    options.setdefault("attempts", 3)
    return ResilientLLM(primary=primary, fallback=fallback, base_delay=0.5, sleep=sleep, **options)


def _all_attempts_failed():
    llm = _resilient(_primary(ALWAYS), _fallback(ALWAYS))
    with pytest.raises(AllAttemptsFailed) as raised:
        llm("system", "prompt")
    return raised.value


# ---------- primary answers first time ----------


def test_resilient_llm_primary_answers_first_time_calls_it_once():
    primary = _primary(0)

    _resilient(primary, exploding_llm(NO_FALLBACK))("system", "prompt")

    assert primary.calls == 1


def test_resilient_llm_primary_answers_first_time_returns_its_response():
    response = _resilient(_primary(0), exploding_llm(NO_FALLBACK))("system", "prompt")

    assert response.model == "fake-primary"


def test_resilient_llm_primary_answers_first_time_does_not_sleep():
    delays = []

    _resilient(_primary(0), exploding_llm(NO_FALLBACK), delays)("system", "prompt")

    assert delays == []


def test_resilient_llm_primary_response_is_not_marked_fallback():
    response = _resilient(_primary(0), exploding_llm(NO_FALLBACK))("system", "prompt")

    assert response.fallback_used is False


# ---------- primary times out twice, then answers ----------


def test_resilient_llm_two_timeouts_then_success_calls_primary_three_times():
    primary = _primary(2)

    _resilient(primary, exploding_llm(NO_FALLBACK))("system", "prompt")

    assert primary.calls == 3


def test_resilient_llm_backs_off_exponentially():
    delays = []

    _resilient(_primary(2), exploding_llm(NO_FALLBACK), delays)("system", "prompt")

    assert delays == [0.5, 1.0]


def test_resilient_llm_backoff_doubles_each_time():
    # Three waits, because with two, linear (0.5, 1.0) and doubling (0.5, 1.0) look the same.
    delays = []

    _resilient(_primary(3), exploding_llm(NO_FALLBACK), delays, attempts=4)("system", "prompt")

    assert delays == [0.5, 1.0, 2.0]


def test_resilient_llm_two_timeouts_then_success_returns_primary_response():
    response = _resilient(_primary(2), exploding_llm(NO_FALLBACK))("system", "prompt")

    assert response.model == "fake-primary"


@pytest.mark.parametrize(
    "error", [LLMTimeout, LLMRateLimited, LLMServerError], ids=lambda e: e.__name__
)
def test_resilient_llm_retries_every_transient_error(error):
    primary = _primary(1, error=error)

    _resilient(primary, exploding_llm(NO_FALLBACK))("system", "prompt")

    assert primary.calls == 2


# ---------- primary fails every attempt, fallback answers ----------


def test_resilient_llm_primary_exhausted_returns_fallback_response():
    response = _resilient(_primary(ALWAYS), _fallback())("system", "prompt")

    assert response.model == "fake-fallback"


def test_resilient_llm_fallback_response_is_marked_fallback():
    response = _resilient(_primary(ALWAYS), _fallback())("system", "prompt")

    assert response.fallback_used is True


def test_resilient_llm_tries_primary_three_times_before_fallback():
    primary = _primary(ALWAYS)

    _resilient(primary, _fallback())("system", "prompt")

    assert primary.calls == 3


def test_resilient_llm_does_not_sleep_before_fallback():
    # The fallback is a different model, so there is nothing to wait out.
    delays = []

    _resilient(_primary(ALWAYS), _fallback(), delays)("system", "prompt")

    assert delays == [0.5, 1.0]


def test_resilient_llm_attempts_on_primary_are_configurable():
    primary = _primary(ALWAYS)

    _resilient(primary, _fallback(), attempts=2)("system", "prompt")

    assert primary.calls == 2


# ---------- primary and fallback both fail ----------


def test_resilient_llm_every_attempt_failed_raises_all_attempts_failed():
    with pytest.raises(AllAttemptsFailed):
        _resilient(_primary(ALWAYS), _fallback(ALWAYS))("system", "prompt")


def test_resilient_llm_all_attempts_failed_lists_four_attempts():
    assert len(_all_attempts_failed().attempts) == 4


def test_resilient_llm_all_attempts_failed_records_each_error_type():
    error_types = [attempt.error_type for attempt in _all_attempts_failed().attempts]

    assert error_types == ["LLMTimeout"] * 4


def test_resilient_llm_all_attempts_failed_message_counts_per_model():
    assert str(_all_attempts_failed()) == (
        "failed after 4 attempts (3 on fake-primary, 1 on fake-fallback)"
    )


# ---------- last resort: another vendor, after both models fail ----------

NO_LAST_RESORT = "last resort must not be called"


def _last_resort(fail_times=0):
    return FlakyLLM(fail_times=fail_times, error=LLMTimeout, then="{}", model="fake-other-vendor")


def _every_attempt_with_last_resort_failed():
    llm = _resilient(_primary(ALWAYS), _fallback(ALWAYS), last_resort=_last_resort(ALWAYS))
    with pytest.raises(AllAttemptsFailed) as raised:
        llm("system", "prompt")
    return raised.value


def test_resilient_llm_fallback_failed_returns_last_resort_response():
    llm = _resilient(_primary(ALWAYS), _fallback(ALWAYS), last_resort=_last_resort())

    assert llm("system", "prompt").model == "fake-other-vendor"


def test_resilient_llm_last_resort_response_is_marked_fallback():
    llm = _resilient(_primary(ALWAYS), _fallback(ALWAYS), last_resort=_last_resort())

    assert llm("system", "prompt").fallback_used is True


def test_resilient_llm_last_resort_is_tried_once():
    last_resort = _last_resort(ALWAYS)

    with pytest.raises(AllAttemptsFailed):
        _resilient(_primary(ALWAYS), _fallback(ALWAYS), last_resort=last_resort)("s", "p")

    assert last_resort.calls == 1


def test_resilient_llm_fallback_answered_does_not_call_last_resort():
    llm = _resilient(_primary(ALWAYS), _fallback(), last_resort=exploding_llm(NO_LAST_RESORT))

    assert llm("system", "prompt").model == "fake-fallback"


def test_resilient_llm_primary_answered_does_not_call_last_resort():
    llm = _resilient(
        _primary(0), exploding_llm(NO_FALLBACK), last_resort=exploding_llm(NO_LAST_RESORT)
    )

    assert llm("system", "prompt").model == "fake-primary"


def test_resilient_llm_does_not_sleep_before_last_resort():
    # Another vendor: nothing to wait out, like the fallback.
    delays = []
    llm = _resilient(_primary(ALWAYS), _fallback(ALWAYS), delays, last_resort=_last_resort())

    llm("system", "prompt")

    assert delays == [0.5, 1.0]


def test_resilient_llm_all_attempts_failed_with_last_resort_lists_five_attempts():
    assert len(_every_attempt_with_last_resort_failed().attempts) == 5


def test_resilient_llm_all_attempts_failed_message_names_the_last_resort():
    assert str(_every_attempt_with_last_resort_failed()) == (
        "failed after 5 attempts (3 on fake-primary, 1 on fake-fallback, 1 on fake-other-vendor)"
    )


def test_resilient_llm_without_last_resort_fails_after_the_fallback():
    # No last resort configured: the same four attempts as before.
    assert len(_all_attempts_failed().attempts) == 4


# ---------- settings come from config/models.toml ----------


@pytest.mark.parametrize("missing", ["attempts", "base_delay"])
def test_resilient_llm_has_no_default_for_retry_settings(missing):
    # Attempts and backoff are set in config/models.toml [retry]; no second copy in code.
    settings = {"attempts": 3, "base_delay": 0.5}
    del settings[missing]

    with pytest.raises(TypeError, match=missing):
        ResilientLLM(primary=_primary(0), fallback=_fallback(), **settings)


# ---------- request rejected: our configuration is wrong ----------


def test_resilient_llm_rejected_request_is_raised():
    llm = _resilient(_primary(ALWAYS, error=LLMRequestRejected), exploding_llm(NO_FALLBACK))

    with pytest.raises(LLMRequestRejected):
        llm("system", "prompt")


def test_resilient_llm_rejected_request_is_not_retried():
    primary = _primary(ALWAYS, error=LLMRequestRejected)

    with pytest.raises(LLMRequestRejected):
        _resilient(primary, exploding_llm(NO_FALLBACK))("system", "prompt")

    assert primary.calls == 1
