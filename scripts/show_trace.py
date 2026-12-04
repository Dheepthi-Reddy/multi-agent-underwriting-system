"""Print a per-agent table for each case from traces/<case>.jsonl. Free: no API call.

    python scripts/show_trace.py              # CASE-A, CASE-B and CASE-C
    python scripts/show_trace.py CASE-C       # one case
    python scripts/show_trace.py CASE-C --full    # also each attempt's (masked) input and output
"""

import sys
from pathlib import Path

from underwriting.reports import case_summary, read_trace, trace_table

TRACES = Path(__file__).resolve().parents[1] / "traces"
CASES = ["CASE-A", "CASE-B", "CASE-C"]
HEADER = (
    f"{'agent':<15}{'status':<8}{'tries':>5}  {'ms':>8}{'in':>7}{'out':>6}{'cost $':>10}  model"
)


def _cost(value):
    return "unpriced" if value is None else f"{value:.5f}"


def show(case_id, full=False):
    path = TRACES / f"{case_id}.jsonl"
    if not path.exists():
        print(f"=== {case_id}: no trace; run python -m underwriting {case_id} first\n")
        return
    spans = read_trace(path)
    print(f"=== {case_id}")
    print(HEADER)
    for row in trace_table(spans):
        print(
            f"{row['agent']:<15}{row['status']:<8}{row['attempts']:>5}  "
            f"{row['duration_ms']:>8.0f}{row['input_tokens']:>7}{row['output_tokens']:>6}"
            f"{_cost(row['cost_usd']):>10}  {row['models']}"
        )
    total = case_summary(spans)
    print(
        f"{'total':<15}{'':<8}{total['calls']:>5}  {total['duration_ms']:>8.0f}"
        f"{total['input_tokens']:>7}{total['output_tokens']:>6}{_cost(total['cost_usd']):>10}\n"
    )
    if full:
        for span in (span for span in spans if span["kind"] == "attempt"):
            where = f"{span['agent']} attempt {span['attempt']}"
            print(f"--- {where} ({span['model']}, {span['status']})")
            print(f"input:\n{span['input']}\noutput:\n{span['output'] or span.get('error')}\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    full = "--full" in args
    for case_id in [arg for arg in args if arg != "--full"] or CASES:
        show(case_id, full=full)
