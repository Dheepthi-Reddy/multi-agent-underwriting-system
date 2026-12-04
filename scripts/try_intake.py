"""Run the real intake agent once on each mock application and print what it proposes.

Code reads the form; only the statement is sent to the model.

Calls the paid Anthropic API: one call per case (more only if one is retried), well under
1 cent for all three. Needs ANTHROPIC_API_KEY in .env. Nothing is written to disk.

    python scripts/try_intake.py              # CASE-A, CASE-B and CASE-C
    python scripts/try_intake.py CASE-C       # one case
"""

import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from underwriting.agents.intake import intake_agent
from underwriting.applications import load_application
from underwriting.llm import LLMError
from underwriting.llm.anthropic_adapter import AnthropicLLM, anthropic_client
from underwriting.llm.resilient import ResilientLLM

APPLICATIONS = Path(__file__).resolve().parents[1] / "data" / "applications"
CASES = ["CASE-A", "CASE-B", "CASE-C"]
USAGE = {"input_tokens", "output_tokens", "model"}


def build_llm():
    """Fast tier for intake: Sonnet 5.5 with thinking off, Opus 5.5 as the fallback."""
    client = anthropic_client(timeout=60.0)
    primary = AnthropicLLM(
        "claude-sonnet-5-5", client=client, effort="low", thinking={"type": "between_tools"}
    )
    # Opus 5.5 always thinks (adaptive), and thinking counts towards max_tokens.
    fallback = AnthropicLLM("claude-opus-5-5", client=client, effort="low", max_tokens=4096)
    return ResilientLLM(primary=primary, fallback=fallback)


def main(case_ids):
    load_dotenv()
    llm = build_llm()
    for case_id in case_ids:
        application = load_application(APPLICATIONS / f"{case_id}.json")
        started = time.monotonic()
        try:
            proposal = intake_agent(application, llm=llm)
        except LLMError as error:
            print(f"=== {case_id}: {type(error).__name__}: {error}\n")
            continue
        seconds = time.monotonic() - started
        print(
            f"=== {case_id}: {proposal.model}, {proposal.input_tokens} tokens in, "
            f"{proposal.output_tokens} out, {seconds:.1f}s"
        )
        print(json.dumps(proposal.model_dump(mode="json", exclude=USAGE), indent=2), "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or CASES)
