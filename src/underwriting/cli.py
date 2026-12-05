"""Run cases end to end with the real models: python -m underwriting CASE-A CASE-B CASE-C

Failure drill (risk scoring on one case times out; the rest runs normally):
    python -m underwriting CASE-C --simulate-timeout CASE-C                  # fallback recovers
    python -m underwriting CASE-C --simulate-timeout CASE-C --fallback-down  # case escalates

Calls the paid Anthropic API, and Azure OpenAI only as the last resort. Needs the variables
config/models.toml [providers] names (ANTHROPIC_API_KEY, AZURE_OPENAI_API_KEY,
AZURE_OPENAI_ENDPOINT) in .env. For each case it writes the ledger to runs/<case>.jsonl and
the trace to traces/<case>.jsonl (both git-ignored), replacing any earlier run of that case,
and prints one line. An escalated case is a designed outcome, not a crash, so the exit code
stays 0.
"""

import argparse
import os
from datetime import UTC, date, datetime
from pathlib import Path

from dotenv import load_dotenv

from underwriting.applications import identifiers, load_application
from underwriting.faults import inject_timeouts
from underwriting.ledger import Ledger
from underwriting.lookups import Lookups
from underwriting.model_config import AGENTS, llm_for, load_model_config, prices, require_api_key
from underwriting.pipeline import run_case
from underwriting.rulebook import load_rulebook
from underwriting.tracing import Tracer

ROOT = Path(__file__).resolve().parents[2]
CASES = ["CASE-A", "CASE-B", "CASE-C"]


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m underwriting")
    parser.add_argument("cases", nargs="*", default=CASES, help="case ids, default all three")
    parser.add_argument(
        "--simulate-timeout", metavar="CASE_ID", help="make risk scoring time out on this case"
    )
    parser.add_argument(
        "--fallback-down",
        action="store_true",
        help="with --simulate-timeout: the fallback model times out too, so the case escalates",
    )
    return parser.parse_args(argv)


def fault_for(case_id, agent, args):
    """The simulated-timeout mode for this case and agent, or None."""
    if args.simulate_timeout != case_id or agent != "risk_scoring":
        return None
    return "all" if args.fallback_down else "primary"


def summary(result):
    """One line per case, e.g. 'CASE-B deny (score 100, high) rules: KO-2'."""
    if result.status == "ESCALATED_TO_HUMAN":
        return f"{result.case_id} escalated: {result.escalation_reason}"
    scored = "not scored" if result.score is None else f"score {result.score}, {result.band}"
    line = f"{result.case_id} {result.decision} ({scored})"
    if result.rules:
        line += f" rules: {', '.join(result.rules)}"
    return line


def main(argv=None):
    args = parse_args(argv)
    load_dotenv(ROOT / ".env")
    config = load_model_config(ROOT / "config" / "models.toml")
    require_api_key(os.environ, config)
    rulebook = load_rulebook(ROOT / "config" / "rulebook.toml")
    lookups = Lookups.from_dir(ROOT / "data" / "lookups")
    as_of = date.today()

    for case_id in args.cases:
        application = load_application(ROOT / "data" / "applications" / f"{case_id}.json")
        trace_path = ROOT / "traces" / f"{case_id}.jsonl"
        ledger_path = ROOT / "runs" / f"{case_id}.jsonl"
        for path in (trace_path, ledger_path):
            path.unlink(missing_ok=True)  # a fresh run, not a resumed one
        tracer = Tracer(
            case_id,
            clock=lambda: datetime.now(UTC),
            prices=prices(config),
            identifiers=identifiers(application),
            path=trace_path,
        )
        result = run_case(
            case_id,
            application,
            llms={agent: _llm(agent, case_id, config, tracer, args) for agent in AGENTS},
            lookups=lookups,
            rulebook=rulebook,
            as_of=as_of,
            tracer=tracer,
            ledger=Ledger(case_id, path=ledger_path),
        )
        print(summary(result))
    return 0


def _llm(agent, case_id, config, tracer, args):
    """The agent's client, traced per attempt, with any simulated timeout beneath the tracer."""
    inject = inject_timeouts(fault_for(case_id, agent, args))

    def wrap(client, *, fallback):
        return tracer.wrap(inject(client, fallback=fallback), fallback=fallback)

    return llm_for(agent, config, wrap=wrap)
