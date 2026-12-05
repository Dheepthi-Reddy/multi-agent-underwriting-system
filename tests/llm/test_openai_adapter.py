"""OpenAILLM: a second vendor behind the same llm(system, prompt) shape, tested on a fake SDK.

It is the last resort when both Claude models fail, so a whole-vendor outage is not a dead
end. No test here calls the API. The fake client records each request and returns or raises
what the test scripts, using the SDK's own exception classes.
"""

from types import SimpleNamespace

import httpx2
import openai
import pytest

from underwriting.llm import (
    InvalidLLMOutput,
    LLMRateLimited,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
)
from underwriting.llm.openai_adapter import OpenAILLM, openai_client

MODEL = "gpt-6.2-sol"
_REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/responses")


def _status_error(error_class, status):
    return error_class("simulated", response=httpx2.Response(status, request=_REQUEST), body=None)


def _message(*parts):
    return SimpleNamespace(type="message", content=list(parts))


def _text(text):
    return SimpleNamespace(type="output_text", text=text)


def _response(text='{"ok": true}', *, status="completed", reason=None, tokens=(321, 45),
              output=None, model="gpt-6.2-sol-2026-11-20"):  # fmt: skip
    return SimpleNamespace(
        status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        output=output if output is not None else [_message(_text(text))],
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]),
        model=model,
    )


class FakeOpenAIClient:
    """Has the SDK's client.responses.create(**request) shape. Records every request."""

    def __init__(self, outcome=None):
        self.outcome = outcome if outcome is not None else _response()
        self.requests = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


# max_tokens and effort have no default in code: llm_for passes them from config/models.toml.
SETTINGS = {"max_tokens": 8192, "effort": "low"}


def _llm(client, **options):
    return OpenAILLM(MODEL, client=client, **{**SETTINGS, **options})


def _sent(**options):
    """Call the adapter once and return the request it sent."""
    client = FakeOpenAIClient()
    _llm(client, **options)("the system prompt", "the user prompt")
    return client.requests[0]


def _call(outcome):
    return _llm(FakeOpenAIClient(outcome))("system", "prompt")


# SDK exceptions and the error each must become. Transient ones are retried by ResilientLLM.
SDK_ERRORS = [
    {"id": "timeout", "sdk": openai.APITimeoutError(request=_REQUEST), "ours": LLMTimeout},
    {"id": "429", "sdk": _status_error(openai.RateLimitError, 429), "ours": LLMRateLimited},
    {"id": "500", "sdk": _status_error(openai.InternalServerError, 500), "ours": LLMServerError},
    {
        "id": "connection",
        "sdk": openai.APIConnectionError(request=_REQUEST),
        "ours": LLMServerError,
    },
    {"id": "400", "sdk": _status_error(openai.BadRequestError, 400), "ours": LLMRequestRejected},
    {
        "id": "401",
        "sdk": _status_error(openai.AuthenticationError, 401),
        "ours": LLMRequestRejected,
    },
    {"id": "404", "sdk": _status_error(openai.NotFoundError, 404), "ours": LLMRequestRejected},
]


# ---------- the request ----------


def test_openai_llm_sends_the_model():
    assert _sent()["model"] == MODEL


def test_openai_llm_sends_the_system_prompt_as_instructions():
    assert _sent()["instructions"] == "the system prompt"


def test_openai_llm_sends_the_prompt_as_input():
    assert _sent()["input"] == "the user prompt"


def test_openai_llm_sends_max_tokens_as_max_output_tokens():
    # Reasoning tokens count towards it, as Opus's thinking counts towards max_tokens.
    assert _sent(max_tokens=900)["max_output_tokens"] == 900


def test_openai_llm_sends_effort_as_reasoning_effort():
    assert _sent(effort="medium")["reasoning"] == {"effort": "medium"}


def test_openai_llm_asks_openai_not_to_store_the_response():
    # The applicant's statement reaches a second vendor: keep nothing there we do not need.
    assert _sent()["store"] is False


# ---------- the response ----------


def test_openai_llm_returns_the_reply_text():
    assert _call(_response(text='{"score": 18}')).text == '{"score": 18}'


def test_openai_llm_leaves_reasoning_out_of_the_text():
    reasoning = SimpleNamespace(type="reasoning", summary=[])
    response = _call(_response(output=[reasoning, _message(_text('{"score": 18}'))]))

    assert response.text == '{"score": 18}'


def test_openai_llm_reports_input_tokens():
    assert _call(_response(tokens=(654, 45))).input_tokens == 654


def test_openai_llm_reports_output_tokens():
    assert _call(_response(tokens=(654, 87))).output_tokens == 87


def test_openai_llm_reports_the_configured_model():
    # The API may answer with a dated snapshot id; the tracer prices by the configured id,
    # so reporting the snapshot would make every OpenAI call "unpriced".
    assert _call(_response(model="gpt-6.2-sol-2026-11-20")).model == MODEL


def test_openai_llm_exposes_its_model():
    assert _llm(FakeOpenAIClient()).model == MODEL


@pytest.mark.parametrize("missing", ["max_tokens", "effort"])
def test_openai_llm_has_no_default_for_config_settings(missing):
    settings = dict(SETTINGS)
    del settings[missing]

    with pytest.raises(TypeError, match=missing):
        OpenAILLM(MODEL, client=FakeOpenAIClient(), **settings)


def test_openai_llm_reply_cut_off_raises_invalid_llm_output():
    # Truncated JSON is a bad reply: the gatekeeper reruns once, then escalates.
    with pytest.raises(InvalidLLMOutput, match="max_output_tokens"):
        _call(_response(status="incomplete", reason="max_output_tokens"))


def test_openai_llm_content_filter_raises_invalid_llm_output():
    with pytest.raises(InvalidLLMOutput, match="content_filter"):
        _call(_response(status="incomplete", reason="content_filter"))


def test_openai_llm_refusal_raises_invalid_llm_output():
    refusal = SimpleNamespace(type="refusal", refusal="I can't help with that.")

    with pytest.raises(InvalidLLMOutput, match="refus"):
        _call(_response(output=[_message(refusal)]))


def test_openai_llm_failed_response_raises_server_error():
    # A failure on OpenAI's side is transient, like a 500.
    with pytest.raises(LLMServerError):
        _call(_response(status="failed"))


# ---------- SDK errors become ours ----------


@pytest.mark.parametrize("case", SDK_ERRORS, ids=lambda c: c["id"])
def test_openai_llm_maps_sdk_error(case):
    with pytest.raises(case["ours"]):
        _call(case["sdk"])


def test_openai_llm_keeps_the_sdk_error_as_cause():
    sdk_error = _status_error(openai.RateLimitError, 429)

    with pytest.raises(LLMRateLimited) as raised:
        _call(sdk_error)

    assert raised.value.__cause__ is sdk_error


# ---------- the real client ----------


def test_openai_client_turns_off_sdk_retries(monkeypatch):
    # ResilientLLM owns retries. SDK retries would multiply its attempts and hide the backoff.
    monkeypatch.setenv("TEST_OPENAI_KEY", "test-key-not-used")

    assert openai_client(timeout=30.0, api_key_env="TEST_OPENAI_KEY").max_retries == 0


def test_openai_client_sets_the_timeout(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_KEY", "test-key-not-used")

    assert openai_client(timeout=30.0, api_key_env="TEST_OPENAI_KEY").timeout == 30.0


def test_openai_client_reads_the_key_from_the_configured_variable(monkeypatch):
    # The variable's name is in config/models.toml; the key itself only ever in .env.
    monkeypatch.setenv("TEST_OPENAI_KEY", "test-key-not-used")

    assert openai_client(timeout=30.0, api_key_env="TEST_OPENAI_KEY").api_key == (
        "test-key-not-used"
    )


# ---------- Azure OpenAI: same SDK and Responses API, a deployment and an endpoint ----------

AZURE_ENDPOINT = "https://example-resource.openai.azure.com/openai/v1/"


def test_openai_llm_sends_the_deployment_as_the_model_when_set():
    # Azure routes a request by deployment name, which need not match the model id.
    assert _sent(deployment="uw-gpt")["model"] == "uw-gpt"


def test_openai_llm_reports_the_model_id_not_the_deployment():
    # Prices are keyed by model id in config/models.toml; a deployment name has none.
    llm = _llm(FakeOpenAIClient(), deployment="uw-gpt")

    assert llm("system", "prompt").model == MODEL


def test_openai_client_uses_the_endpoint_from_the_configured_variable(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_KEY", "test-key-not-used")
    monkeypatch.setenv("TEST_ENDPOINT", AZURE_ENDPOINT)

    client = openai_client(
        timeout=30.0, api_key_env="TEST_OPENAI_KEY", base_url_env="TEST_ENDPOINT"
    )

    assert str(client.base_url) == AZURE_ENDPOINT


def test_openai_client_without_an_endpoint_variable_calls_openai(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_KEY", "test-key-not-used")

    client = openai_client(timeout=30.0, api_key_env="TEST_OPENAI_KEY")

    assert "api.openai.com" in str(client.base_url)
