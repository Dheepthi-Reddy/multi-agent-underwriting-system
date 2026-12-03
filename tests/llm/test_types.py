import dataclasses

import pytest

from underwriting.llm import LLMResponse


def test_llm_response_total_tokens_is_input_plus_output():
    response = LLMResponse(text="{}", input_tokens=100, output_tokens=20, model="fake")

    assert response.total_tokens == 120


def test_llm_response_is_immutable():
    response = LLMResponse(text="{}", input_tokens=100, output_tokens=20, model="fake")

    with pytest.raises(dataclasses.FrozenInstanceError):
        response.input_tokens = 0
