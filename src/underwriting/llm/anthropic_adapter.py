"""AnthropicLLM: the Claude API behind the llm(system, prompt) -> LLMResponse shape."""


class AnthropicLLM:
    def __init__(self, model, *, client, max_tokens=1024, effort="low", thinking=None):
        raise NotImplementedError


def anthropic_client(*, timeout):
    raise NotImplementedError
