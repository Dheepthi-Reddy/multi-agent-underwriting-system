"""Run cases end to end with the real models: python -m underwriting CASE-A CASE-B CASE-C

Calls the paid Anthropic API. Needs ANTHROPIC_API_KEY in .env. For each case it writes the
ledger to runs/<case>.jsonl and the trace to traces/<case>.jsonl (both git-ignored), replacing
any earlier run of that case, and prints one line. An escalated case is a designed outcome,
not a crash, so the exit code stays 0.
"""

import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from dotenv import load_dotenv

from underwriting.applications import identifiers, load_application
from underwriting.ledger import Ledger
from underwriting.lookups import Lookups
from underwriting.model_config import AGENTS, llm_for, load_model_config, prices, require_api_key
from underwriting.pipeline import run_case
from underwriting.rulebook import load_rulebook
from underwriting.tracing import Tracer

ROOT = Path(__file__).resolve().parents[2]
CASES = ["CASE-A", "CASE-B", "CASE-C"]


def summary(result):
    """One line per case, e.g. 'CASE-B deny (score 100, high) rules: KO-2'."""
    if result.status == "ESCALATED_TO_HUMAN":
        return f"{result.case_id} escalated: {result.escalation_reason}"
    line = f"{result.case_id} {result.decision} (score {result.score}, {result.band})"
    if result.rules:
        line += f" rules: {', '.join(result.rules)}"
    return line


def main(argv=None):
    case_ids = (sys.argv[1:] if argv is None else argv) or CASES
    load_dotenv(ROOT / ".env")
    require_api_key(os.environ)
    config = load_model_config(ROOT / "config" / "models.toml")
    rulebook = load_rulebook(ROOT / "config" / "rulebook.toml")
    lookups = Lookups.from_dir(ROOT / "data" / "lookups")
    as_of = date.today()

    for case_id in case_ids:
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
            llms={agent: llm_for(agent, config, wrap=tracer.wrap) for agent in AGENTS},
            lookups=lookups,
            rulebook=rulebook,
            as_of=as_of,
            tracer=tracer,
            ledger=Ledger(case_id, path=ledger_path),
        )
        print(summary(result))
    return 0
