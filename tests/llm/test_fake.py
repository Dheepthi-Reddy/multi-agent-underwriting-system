"""The fakes behave exactly as every other test assumes."""

import pytest

from underwriting.llm import LLMTimeout
from underwriting.llm.fake import FlakyLLM, RecordingLLM, exploding_llm, scripted_llm, stub_llm


def _call_through_failures(llm, failures):
    """Call `llm` until it has raised `failures` times, then return its next response."""
    for _ in range(failures):
        with pytest.raises(LLMTimeout):
            llm("system", "prompt")
    return llm("system", "prompt")


# ---------- stub_llm ----------


def test_stub_llm_returns_configured_text():
    assert stub_llm('{"ok": true}')("system", "prompt").text == '{"ok": true}'


def test_stub_llm_reports_configured_input_tokens():
    assert stub_llm("{}", input_tokens=250)("system", "prompt").input_tokens == 250


# ---------- scripted_llm ----------


def test_scripted_llm_returns_replies_in_call_order():
    llm = scripted_llm(["first", "second"])

    replies = [llm("system", "prompt").text, llm("system", "prompt").text]

    assert replies == ["first", "second"]


def test_scripted_llm_out_of_replies_raises_assertion_error():
    llm = scripted_llm(["only"])
    llm("system", "prompt")

    with pytest.raises(AssertionError, match="ran out of replies"):
        llm("system", "prompt")


# ---------- FlakyLLM ----------


def test_flaky_llm_raises_configured_error_on_first_call():
    # Sanity check of the fake: this is the failure the retry code must absorb.
    with pytest.raises(LLMTimeout):
        FlakyLLM(fail_times=1, error=LLMTimeout, then="{}")("system", "prompt")


def test_flaky_llm_answers_after_configured_failures():
    flaky = FlakyLLM(fail_times=2, error=LLMTimeout, then='{"score": 18}')

    response = _call_through_failures(flaky, failures=2)

    assert response.text == '{"score": 18}'


def test_flaky_llm_counts_every_call():
    flaky = FlakyLLM(fail_times=2, error=LLMTimeout, then="{}")

    _call_through_failures(flaky, failures=2)

    assert flaky.calls == 3


# ---------- RecordingLLM ----------


def test_recording_llm_keeps_every_prompt_in_call_order():
    llm = RecordingLLM("{}")
    llm("system", "first prompt")
    llm("system", "second prompt")

    assert llm.prompts == ["first prompt", "second prompt"]


def test_recording_llm_returns_configured_text():
    assert RecordingLLM('{"ok": true}')("system", "prompt").text == '{"ok": true}'


# ---------- exploding_llm ----------


def test_exploding_llm_raises_assertion_error_with_reason():
    llm = exploding_llm("LLM must not be called when KO-1 has fired")

    with pytest.raises(AssertionError, match="KO-1"):
        llm("system", "prompt")
