"""The free report scripts run against the real config/models.toml.

A config change once broke scripts/cost_report.py while every unit test passed, because no
trace exists in CI to reach the line that read the old field. Here each script reads a
one-span trace written to a temporary folder.
"""

import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPANS = [
    {"kind": "attempt", "case_id": "CASE-T", "agent": "intake", "attempt": 1,
     "model": "claude-sonnet-5-5", "fallback_used": False, "duration_ms": 1000.0,
     "input_tokens": 300, "output_tokens": 80, "cost_usd": 0.0014, "status": "ok",
     "error_type": None, "input": "masked", "output": "{}"},
    {"kind": "agent", "case_id": "CASE-T", "agent": "intake", "duration_ms": 1001.0,
     "attempts": 1, "input_tokens": 300, "output_tokens": 80, "cost_usd": 0.0014,
     "status": "ok", "error_type": None, "input": "the application, masked",
     "output": '{"facts": {}}'},
    {"kind": "agent", "case_id": "CASE-T", "agent": "risk_scoring", "duration_ms": 0.0,
     "attempts": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
     "status": "skipped", "error_type": None, "reason": "knock-out KO-2"},
]  # fmt: skip


def _script(name, root):
    """Load scripts/<name>.py as a module, pointed at `root` instead of the repo."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = root
    module.TRACES = root / "traces"
    return module


def _root_with_trace(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "models.toml", tmp_path / "config" / "models.toml")
    (tmp_path / "traces").mkdir()
    lines = "".join(json.dumps(span) + "\n" for span in SPANS)
    (tmp_path / "traces" / "CASE-T.jsonl").write_text(lines)
    return tmp_path


def test_cost_report_prints_totals_from_a_trace(tmp_path, capsys):
    _script("cost_report", _root_with_trace(tmp_path)).main(["CASE-T"])

    assert "per 1,000 cases, real time: $1.40" in capsys.readouterr().out


def test_cost_report_names_every_pricing_source(tmp_path, capsys):
    _script("cost_report", _root_with_trace(tmp_path)).main(["CASE-T"])

    out = capsys.readouterr().out
    assert ("platform.claude.com" in out, "azure.microsoft.com" in out) == (True, True)


def test_show_trace_prints_the_agent_row(tmp_path, capsys):
    _script("show_trace", _root_with_trace(tmp_path)).show("CASE-T")

    assert "claude-sonnet-5-5" in capsys.readouterr().out


def test_show_trace_prints_a_skipped_step_with_its_reason(tmp_path, capsys):
    _script("show_trace", _root_with_trace(tmp_path)).show("CASE-T")

    assert "skipped: knock-out KO-2" in capsys.readouterr().out


def test_show_trace_full_prints_what_each_step_received_and_produced(tmp_path, capsys):
    _script("show_trace", _root_with_trace(tmp_path)).show("CASE-T", full=True)

    out = capsys.readouterr().out
    assert ("the application, masked" in out, '"facts": {}' in out) == (True, True)


def test_show_trace_full_indents_json_so_it_reads_in_a_screenshot(tmp_path, capsys):
    _script("show_trace", _root_with_trace(tmp_path)).show("CASE-T", full=True)

    assert '{\n  "facts": {}\n}' in capsys.readouterr().out
