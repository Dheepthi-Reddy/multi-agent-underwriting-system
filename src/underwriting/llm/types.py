from dataclasses import dataclass


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    fallback_used: bool = False  # set by ResilientLLM when the fallback model answered

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens
