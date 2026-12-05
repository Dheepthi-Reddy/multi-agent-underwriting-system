"""Cost and latency across cases, from traces/*.jsonl and config/models.toml. Free: no API call.

    python scripts/cost_report.py            # CASE-A, CASE-B and CASE-C
"""

import sys
from pathlib import Path

from underwriting.model_config import load_model_config
from underwriting.reports import case_summary, cost_totals, read_trace

ROOT = Path(__file__).resolve().parents[1]
CASES = ["CASE-A", "CASE-B", "CASE-C"]


def _usd(value, places=5):
    return "unpriced" if value is None else f"${value:.{places}f}"


def main(case_ids):
    config = load_model_config(ROOT / "config" / "models.toml")
    summaries = []
    print(f"{'case':<8}{'calls':>6}{'seconds':>9}{'in':>7}{'out':>6}{'cost':>11}")
    for case_id in case_ids:
        path = ROOT / "traces" / f"{case_id}.jsonl"
        if not path.exists():
            print(f"{case_id:<8} no trace; run python -m underwriting {case_id} first")
            continue
        summary = case_summary(read_trace(path))
        summaries.append(summary)
        print(
            f"{case_id:<8}{summary['calls']:>6}{summary['duration_ms'] / 1000:>9.1f}"
            f"{summary['input_tokens']:>7}{summary['output_tokens']:>6}"
            f"{_usd(summary['cost_usd']):>11}"
        )
    if not summaries:
        print("\nno traces yet: run python -m underwriting first")
        return
    pricing = config.pricing
    totals = cost_totals(summaries, batch_discount=pricing.batch_discount)
    sources = ", ".join(str(provider.pricing_source) for provider in config.providers.values())
    print(f"\nprices checked {pricing.checked_on}: {sources}")
    print(f"{totals['cases']} cases, real time: {_usd(totals['real_time_usd'])}"
          f"   batch: {_usd(totals['batch_usd'])}")  # fmt: skip
    print(f"per 1,000 cases, real time: {_usd(totals['real_time_per_1000_usd'], 2)}"
          f"   batch: {_usd(totals['batch_per_1000_usd'], 2)}")  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:] or CASES)
