"""CaseRecord: the current state of a case, rebuilt from its ledger and nothing else."""

from datetime import UTC, datetime

from tests.builders import (
    a_conflict,
    a_recommendation_proposal,
    a_risk_proposal,
    a_vehicle,
    an_enrichment_proposal,
    an_intake_proposal,
)
from underwriting.ledger import Ledger
from underwriting.record import CaseRecord
from underwriting.schemas import IntakeProposal


def _ledger(path=None):
    return Ledger("CASE-T", path=path, clock=lambda: datetime(2026, 12, 1, tzinfo=UTC))


def _record(*entries):
    """Append (step, kind, data) entries to a fresh ledger and rebuild the record."""
    ledger = _ledger()
    for step, kind, data in entries:
        ledger.append(step=step, kind=kind, data=data)
    return CaseRecord.from_entries(ledger.entries)


def _intake(**overrides):
    return ("intake", "accepted", an_intake_proposal(**overrides))


def _enrichment(**overrides):
    return ("enrichment", "accepted", an_enrichment_proposal(**overrides))


def _risk(**overrides):
    return ("risk_scoring", "accepted", a_risk_proposal(**overrides))


YOUNG_DRIVER = {"factor": "young_driver", "weight": 20, "cites": ["driver_age"], "reason": "22."}


# ---------- empty ----------


def test_case_record_empty_ledger_has_no_facts():
    assert _record().facts == {}


def test_case_record_empty_ledger_is_in_progress():
    assert _record().status == "IN_PROGRESS"


# ---------- intake facts ----------


def test_case_record_intake_fact_has_the_proposed_value():
    assert _record(_intake(annual_mileage=18500)).facts["annual_mileage"].value == 18500


def test_case_record_intake_fact_is_self_reported():
    assert _record(_intake()).facts["annual_mileage"].status == "self_reported"


def test_case_record_intake_fact_source_is_the_application():
    assert _record(_intake()).facts["annual_mileage"].source == "application"


def test_case_record_null_intake_fact_is_missing():
    assert _record(_intake(license_number=None)).facts["license_number"].status == "missing"


def test_case_record_vehicle_fact_id_is_dotted():
    record = _record(_intake(vehicle=a_vehicle(year=2019)))

    assert record.facts["vehicle.year"].value == 2019


def test_case_record_token_usage_is_not_a_fact():
    assert "input_tokens" not in _record(_intake()).facts


def test_case_record_keeps_the_injection_flag():
    assert _record(_intake(injection_suspected=True)).injection_suspected is True


def test_case_record_rejected_proposal_is_never_applied():
    record = _record(("intake", "rejected", an_intake_proposal(annual_mileage=18500)))

    assert "annual_mileage" not in record.facts


# ---------- enrichment facts ----------


def test_case_record_record_count_is_verified():
    record = _record(_intake(), _enrichment(at_fault_claims_5y=1))

    assert record.facts["at_fault_claims_5y"].status == "verified"


def test_case_record_record_count_source_is_the_records():
    record = _record(_intake(), _enrichment())

    assert record.facts["at_fault_claims_5y"].source == "records"


def test_case_record_unknown_record_count_is_missing():
    record = _record(_intake(), _enrichment(violations_5y=None))

    assert record.facts["violations_5y"].status == "missing"


def test_case_record_body_type_is_verified():
    record = _record(_intake(), _enrichment(vehicle_body_type="sports"))

    assert record.facts["vehicle_body_type"].status == "verified"


def test_case_record_body_type_source_is_the_records():
    record = _record(_intake(), _enrichment())

    assert record.facts["vehicle_body_type"].source == "records"


def test_case_record_unknown_body_type_is_missing():
    record = _record(_intake(), _enrichment(vehicle_body_type=None))

    assert record.facts["vehicle_body_type"].status == "missing"


def test_case_record_accident_conflict_marks_disclosure_conflicting():
    record = _record(_intake(), _enrichment(conflicts=[a_conflict()]))

    assert record.facts["disclosed_accidents_5y"].status == "conflicting"


def test_case_record_vehicle_year_conflict_marks_vehicle_year_conflicting():
    conflict = a_conflict(field="vehicle_year", disclosed=2021, on_record=2018)

    record = _record(_intake(), _enrichment(conflicts=[conflict]))

    assert record.facts["vehicle.year"].status == "conflicting"


def test_case_record_keeps_the_conflicts():
    record = _record(_intake(), _enrichment(conflicts=[a_conflict()]))

    assert [conflict.field for conflict in record.conflicts] == ["disclosed_accidents_5y"]


# ---------- escalation ----------


# ---------- risk ----------


def test_case_record_has_no_risk_before_scoring():
    assert _record(_intake(), _enrichment()).risk is None


def test_case_record_keeps_the_risk_score_and_band():
    record = _record(_intake(), _enrichment(), _risk(score=45, band="medium"))

    assert (record.risk.score, record.risk.band) == (45, "medium")


def test_case_record_keeps_the_risk_factors():
    record = _record(_intake(), _enrichment(), _risk(factors=[YOUNG_DRIVER], score=20))

    assert [factor.factor for factor in record.risk.factors] == ["young_driver"]


def test_case_record_risk_holds_no_token_usage():
    # Usage describes the call, not the case; the trace keeps it.
    record = _record(_intake(), _enrichment(), _risk())

    assert set(record.risk.model_dump()) == {"factors", "score", "band"}


def test_case_record_licence_status_is_verified():
    record = _record(_intake(), _enrichment(license_status="suspended"))

    assert record.facts["license_status"].status == "verified"


# ---------- recommendation ----------


def _recommendation(**overrides):
    return ("recommendation", "accepted", a_recommendation_proposal(**overrides))


def test_case_record_has_no_recommendation_before_the_step():
    assert _record(_intake(), _enrichment(), _risk()).recommendation is None


def test_case_record_keeps_the_decision_and_the_rules():
    record = _record(_risk(), _recommendation(decision="refer", rules=["RF-2"]))

    assert (record.recommendation.decision, record.recommendation.rules) == ("refer", ["RF-2"])


def test_case_record_recommendation_holds_no_token_usage():
    record = _record(_risk(), _recommendation())

    assert set(record.recommendation.model_dump()) == {
        "decision",
        "model_decision",
        "rules",
        "rationale",
        "cites",
    }


def test_case_record_escalated_entry_sets_status():
    record = _record(_intake(), ("risk_scoring", "escalated", {"reason": "timed out"}))

    assert record.status == "ESCALATED_TO_HUMAN"


def test_case_record_escalated_entry_keeps_the_reason():
    record = _record(("risk_scoring", "escalated", {"reason": "failed after 4 attempts"}))

    assert record.escalation_reason == "failed after 4 attempts"


# ---------- rebuilt, never stored ----------


def test_case_record_from_reopened_ledger_file_is_the_same(tmp_path):
    # Resuming a case from runs/<case_id>.jsonl gives exactly the record it had. The data is
    # appended as the gatekeeper will append it: dumped from the model, so dates are date objects
    # in memory but strings in the file.
    path = tmp_path / "CASE-T.jsonl"
    original = _ledger(path=path)
    intake = IntakeProposal.model_validate(an_intake_proposal()).model_dump()
    original.append(step="intake", kind="accepted", data=intake)
    original.append(step="enrichment", kind="accepted", data=an_enrichment_proposal())

    reopened = _ledger(path=path)

    assert CaseRecord.from_entries(reopened.entries) == CaseRecord.from_entries(original.entries)
