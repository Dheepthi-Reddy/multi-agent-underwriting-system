"""Reports from traces/<case>.jsonl: a per-agent table for one case, and cost across cases.

Every number comes from the spans the tracer wrote; nothing is estimated here.
"""

import itertools
import json
from pathlib import Path


def read_trace(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def case_summary(spans):
    """Cost, time, tokens and model calls for one case. Cost is None if any is unpriced."""
    agents = [span for span in spans if span["kind"] == "agent"]
    costs = [agent["cost_usd"] for agent in agents]
    return {
        "case_id": agents[0]["case_id"] if agents else None,
        "cost_usd": None if None in costs else sum(costs),
        "duration_ms": sum(agent["duration_ms"] for agent in agents),
        "input_tokens": sum(agent["input_tokens"] for agent in agents),
        "output_tokens": sum(agent["output_tokens"] for agent in agents),
        "calls": sum(1 for span in spans if span["kind"] == "attempt"),
    }


def cost_totals(summaries, *, batch_discount):
    """Real-time and batch totals, and both per 1,000 cases at the average cost per case."""
    costs = [summary["cost_usd"] for summary in summaries]
    if not costs or None in costs:
        return {"cases": len(costs), "real_time_usd": None, "batch_usd": None,
                "real_time_per_1000_usd": None, "batch_per_1000_usd": None}  # fmt: skip
    total = sum(costs)
    per_1000 = total / len(costs) * 1000
    return {
        "cases": len(costs),
        "real_time_usd": total,
        "batch_usd": total * (1 - batch_discount),
        "real_time_per_1000_usd": per_1000,
        "batch_per_1000_usd": per_1000 * (1 - batch_discount),
    }


def trace_table(spans):
    """One row per step, in order: what it received and produced, and for a skipped step why.
    Traces written before steps recorded input and output read with None there."""
    rows = []
    for agent in (span for span in spans if span["kind"] == "agent"):
        attempts = [
            span
            for span in spans
            if span["kind"] == "attempt" and span["agent"] == agent["agent"]
        ]
        rows.append(
            {
                "agent": agent["agent"],
                "status": agent["status"],
                "attempts": agent["attempts"],
                "models": (
                    f"skipped: {agent.get('reason')}"
                    if agent["status"] == "skipped"
                    else _models(attempts)
                ),
                "duration_ms": agent["duration_ms"],
                "input_tokens": agent["input_tokens"],
                "output_tokens": agent["output_tokens"],
                "cost_usd": agent["cost_usd"],
                "input": agent.get("input"),
                "output": agent.get("output"),
            }
        )
    return rows


def _models(attempts):
    """e.g. 'claude-opus-5-5 ×3 timeout → claude-sonnet-5-5', or 'no model call'."""
    if not attempts:
        return "no model call"
    parts = []
    key = lambda span: (span["model"], span["status"], span.get("error_type"))  # noqa: E731
    for (model, status, error_type), group in itertools.groupby(attempts, key=key):
        count = len(list(group))
        if status == "ok":
            parts.append(model if count == 1 else f"{model} ×{count}")
        else:
            error = "timeout" if error_type == "LLMTimeout" else error_type
            parts.append(f"{model} ×{count} {error}")
    return " → ".join(parts)
