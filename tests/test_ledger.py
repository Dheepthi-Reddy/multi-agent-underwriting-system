"""Ledger: the append-only history of one case. The case record is rebuilt from it."""

import json
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from underwriting.ledger import Ledger

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _ledger(case_id="CASE-T", **options):
    return Ledger(case_id, clock=lambda: NOON, **options)


def _append(ledger, step="intake", kind="accepted", data=None):
    return ledger.append(step=step, kind=kind, data=data or {"annual_mileage": 12000})


# ---------- append ----------


def test_ledger_append_numbers_entries_from_one():
    ledger = _ledger()

    entries = [_append(ledger), _append(ledger), _append(ledger)]

    assert [entry.seq for entry in entries] == [1, 2, 3]


def test_ledger_entries_are_in_append_order():
    ledger = _ledger()
    _append(ledger, step="intake")
    _append(ledger, step="enrichment")

    assert [entry.step for entry in ledger.entries] == ["intake", "enrichment"]


def test_ledger_entry_carries_its_case_id():
    assert _append(_ledger(case_id="CASE-Q")).case_id == "CASE-Q"


def test_ledger_entry_is_stamped_by_the_injected_clock():
    assert _append(_ledger()).at == NOON


def test_ledger_unknown_entry_kind_raises_validation_error():
    with pytest.raises(ValidationError):
        _append(_ledger(), kind="overwritten")


# ---------- append-only ----------


def test_ledger_entry_cannot_be_changed():
    entry = _append(_ledger())

    with pytest.raises(ValidationError):
        entry.kind = "rejected"


def test_ledger_entries_cannot_be_removed():
    ledger = _ledger()
    _append(ledger)

    with pytest.raises(AttributeError):
        ledger.entries.pop()


def test_ledger_change_to_appended_data_leaves_entry_unchanged():
    # Nested on purpose: proposals hold lists (conflicts, factors), and a shallow copy shares them.
    data = {"conflicts": [{"field": "vehicle_year"}]}
    entry = _append(_ledger(), data=data)

    data["conflicts"].append({"field": "disclosed_accidents_5y"})

    assert entry.data == {"conflicts": [{"field": "vehicle_year"}]}


# ---------- one ledger per case ----------


def test_ledger_two_cases_do_not_share_entries():
    # No module-level state: a second case starts empty, whatever the first one did.
    first, second = _ledger(case_id="CASE-1"), _ledger(case_id="CASE-2")
    _append(first)

    assert second.entries == ()


# ---------- file: runs/<case_id>.jsonl ----------


def test_ledger_append_writes_one_json_line_per_entry(tmp_path):
    path = tmp_path / "CASE-T.jsonl"
    ledger = _ledger(path=path)
    _append(ledger)
    _append(ledger)

    lines = path.read_text().splitlines()

    assert [json.loads(line)["seq"] for line in lines] == [1, 2]


def test_ledger_reopened_file_has_the_same_entries(tmp_path):
    path = tmp_path / "CASE-T.jsonl"
    original = _ledger(path=path)
    _append(original, data={"annual_mileage": 9000})

    reopened = _ledger(path=path)

    assert reopened.entries == original.entries


def test_ledger_reopened_file_continues_numbering(tmp_path):
    # Resuming a case appends after what is already there, never over it.
    path = tmp_path / "CASE-T.jsonl"
    _append(_ledger(path=path))
    _append(_ledger(path=path))

    assert _append(_ledger(path=path)).seq == 3
