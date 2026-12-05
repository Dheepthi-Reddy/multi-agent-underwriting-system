"""AnthropicLLM: the real model behind the same llm(system, prompt) shape, tested on a fake SDK.

No test here calls the API. The fake client records each request and returns or raises what
the test scripts, using the SDK's own exception classes.
"""

from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from underwriting.llm import (
    InvalidLLMOutput,
    LLMRateLimited,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
)
from underwriting.llm.anthropic_adapter import AnthropicLLM, anthropic_client

MODEL = "claude-sonnet-5-5"
_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(error_class, status):
    return error_class("simulated", response=httpx2.Response(status, request=_REQUEST), body=None)


def _response(text='{"ok": true}', *, stop_reason="end_turn", thinking=None, tokens=(321, 45)):
    blocks = [SimpleNamespace(type="text", text=text)]
    if thinking is not None:
        blocks.insert(0, SimpleNamespace(type="thinking", thinking=thinking))
    return SimpleNamespace(
        content=blocks,
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]),
        model=MODEL,
        stop_reason=stop_reason,
    )


class FakeAnthropicClient:
    """Has the SDK's client.messages.create(**request) shape. Records every request."""

    def __init__(self, outcome=None):
        self.outcome = outcome if outcome is not None else _response()
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


# max_tokens and effort have no default in code: llm_for passes them from config/models.toml.
SETTINGS = {"max_tokens": 1024, "effort": "low"}


def _llm(client, **options):
    return AnthropicLLM(MODEL, client=client, **{**SETTINGS, **options})


def _sent(**options):
    """Call the adapter once and return the request it sent."""
    client = FakeAnthropicClient()
    _llm(client, **options)("the system prompt", "the user prompt")
    return client.requests[0]


def _call(outcome):
    return _llm(FakeAnthropicClient(outcome))("system", "prompt")


# SDK exceptions and the error each must become. Transient ones are retried by ResilientLLM.
SDK_ERRORS = [
    {"id": "timeout", "sdk": anthropic.APITimeoutError(request=_REQUEST), "ours": LLMTimeout},
    {"id": "429", "sdk": _status_error(anthropic.RateLimitError, 429), "ours": LLMRateLimited},
    {"id": "500", "sdk": _status_error(anthropic.InternalServerError, 500), "ours": LLMServerError},
    {"id": "529", "sdk": _status_error(anthropic.OverloadedError, 529), "ours": LLMServerError},
    {
        "id": "connection",
        "sdk": anthropic.APIConnectionError(request=_REQUEST),
        "ours": LLMServerError,
    },
    {
        "id": "400",
        "sdk": _status_error(anthropic.BadRequestError, 400),
        "ours": LLMRequestRejected,
    },
    {
        "id": "401",
        "sdk": _status_error(anthropic.AuthenticationError, 401),
        "ours": LLMRequestRejected,
    },
    {"id": "404", "sdk": _status_error(anthropic.NotFoundError, 404), "ours": LLMRequestRejected},
]


# ---------- the request ----------


def test_anthropic_llm_sends_the_model():
    assert _sent()["model"] == MODEL


def test_anthropic_llm_sends_the_system_prompt_as_system():
    assert _sent()["system"] == "the system prompt"


def test_anthropic_llm_sends_the_prompt_as_one_user_message():
    assert _sent()["messages"] == [{"role": "user", "content": "the user prompt"}]


def test_anthropic_llm_sends_max_tokens():
    assert _sent(max_tokens=900)["max_tokens"] == 900


def test_anthropic_llm_sends_effort():
    assert _sent(effort="low")["output_config"] == {"effort": "low"}


def test_anthropic_llm_sends_thinking_when_set():
    # Sonnet 5.5 turns thinking off this way; {"type": "disabled"} is a 400 on that model.
    assert _sent(thinking={"type": "between_tools"})["thinking"] == {"type": "between_tools"}


def test_anthropic_llm_omits_thinking_when_not_set():
    # Opus 5.5 cannot turn thinking off; leaving it out runs adaptive thinking.
    assert "thinking" not in _sent()


# ---------- the response ----------


def test_anthropic_llm_returns_the_reply_text():
    assert _call(_response(text='{"score": 18}')).text == '{"score": 18}'


def test_anthropic_llm_leaves_thinking_out_of_the_text():
    response = _call(_response(text='{"score": 18}', thinking="Let me weigh the factors."))

    assert response.text == '{"score": 18}'


def test_anthropic_llm_reports_input_tokens():
    assert _call(_response(tokens=(654, 45))).input_tokens == 654


def test_anthropic_llm_reports_output_tokens():
    assert _call(_response(tokens=(654, 87))).output_tokens == 87


def test_anthropic_llm_reports_the_model_that_answered():
    assert _call(_response()).model == MODEL


def test_anthropic_llm_exposes_its_model():
    # ResilientLLM names attempts by it: "3 on claude-sonnet-5-5, 1 on claude-opus-5-5".
    assert _llm(FakeAnthropicClient()).model == MODEL


@pytest.mark.parametrize("missing", ["max_tokens", "effort"])
def test_anthropic_llm_has_no_default_for_config_settings(missing):
    settings = dict(SETTINGS)
    del settings[missing]

    with pytest.raises(TypeError, match=missing):
        AnthropicLLM(MODEL, client=FakeAnthropicClient(), **settings)


def test_anthropic_llm_reply_cut_off_at_max_tokens_raises_invalid_llm_output():
    # Truncated JSON is a bad reply: the gatekeeper reruns once, then escalates.
    with pytest.raises(InvalidLLMOutput, match="max_tokens"):
        _call(_response(stop_reason="max_tokens"))


def test_anthropic_llm_refusal_raises_invalid_llm_output():
    with pytest.raises(InvalidLLMOutput, match="refus"):
        _call(_response(stop_reason="refusal"))


# ---------- SDK errors become ours ----------


@pytest.mark.parametrize("case", SDK_ERRORS, ids=lambda c: c["id"])
def test_anthropic_llm_maps_sdk_error(case):
    with pytest.raises(case["ours"]):
        _call(case["sdk"])


def test_anthropic_llm_keeps_the_sdk_error_as_cause():
    sdk_error = _status_error(anthropic.RateLimitError, 429)

    with pytest.raises(LLMRateLimited) as raised:
        _call(sdk_error)

    assert raised.value.__cause__ is sdk_error


# ---------- the real client ----------


def test_anthropic_client_turns_off_sdk_retries(monkeypatch):
    # ResilientLLM owns retries. SDK retries would multiply its attempts and hide the backoff.
    monkeypatch.setenv("TEST_CLAUDE_KEY", "test-key-not-used")

    assert anthropic_client(timeout=30.0, api_key_env="TEST_CLAUDE_KEY").max_retries == 0


def test_anthropic_client_sets_the_timeout(monkeypatch):
    monkeypatch.setenv("TEST_CLAUDE_KEY", "test-key-not-used")

    assert anthropic_client(timeout=30.0, api_key_env="TEST_CLAUDE_KEY").timeout == 30.0


def test_anthropic_client_reads_the_key_from_the_configured_variable(monkeypatch):
    # The variable's name is in config/models.toml; the key itself only ever in .env.
    monkeypatch.setenv("TEST_CLAUDE_KEY", "test-key-not-used")

    assert anthropic_client(timeout=30.0, api_key_env="TEST_CLAUDE_KEY").api_key == (
        "test-key-not-used"
    )
