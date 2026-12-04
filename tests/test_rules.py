"""Decision rules: knock-outs deny, refer rules refer, and code never changes a decision to approve.

KO-1 licence suspended or revoked; KO-2 DUI or reckless driving in the last 5 years.
RF-1 licensed under 1 year; RF-2 a disclosure the records contradict; RF-3 injection flag;
RF-4 a missing fact; RF-5 high band and the model proposes approve.
"""

import pytest

from tests.builders import a_conflict, a_recommendation_view, a_rulebook
from underwriting.rulebook import parse_rulebook
from underwriting.rules import decide, knockouts, refer_rules
from underwriting.schemas import RecommendationView

KNOCKOUTS = [
    {"id": "clean", "view": {}, "rules": []},
    {"id": "suspended", "view": {"license_status": "suspended"}, "rules": ["KO-1"]},
    {"id": "revoked", "view": {"license_status": "revoked"}, "rules": ["KO-1"]},
    {"id": "dui", "view": {"major_violations_5y": 1}, "rules": ["KO-2"]},
    {
        "id": "both",
        "view": {"license_status": "suspended", "major_violations_5y": 2},
        "rules": ["KO-1", "KO-2"],
    },
    # Unknown is not a knock-out: it refers (RF-4), it does not deny.
    {"id": "status-unknown", "view": {"license_status": None}, "rules": []},
]

REFERS = [
    {"id": "clean", "view": {}, "rules": []},
    {"id": "licensed-under-1-year", "view": {"years_licensed": 0}, "rules": ["RF-1"]},
    {"id": "licensed-exactly-1-year", "view": {"years_licensed": 1}, "rules": []},
    # Unknown is not 0 years: it is missing (RF-4), not new to driving (RF-1).
    {"id": "years-licensed-unknown", "view": {"years_licensed": None}, "rules": ["RF-4"]},
    {"id": "conflict", "view": {"conflicts": [a_conflict()]}, "rules": ["RF-2"]},
    {"id": "injection", "view": {"injection_suspected": True}, "rules": ["RF-3"]},
    {"id": "missing-fact", "view": {"driver_age": None}, "rules": ["RF-4"]},
    {
        "id": "several-in-order",
        "view": {"injection_suspected": True, "years_licensed": 0},
        "rules": ["RF-1", "RF-3"],
    },
]

# (model decision, knock-outs, refer rules, band, final decision).
DECISIONS = [
    pytest.param("approve", [], [], "low", "approve", id="approve-clean"),
    pytest.param("approve", [], ["RF-2"], "low", "refer", id="approve-refer-rule"),
    pytest.param("approve", [], [], "high", "refer", id="approve-high-band"),
    pytest.param("approve", [], [], "medium", "approve", id="approve-medium-band"),
    pytest.param("deny", [], [], "low", "deny", id="deny-kept"),
    pytest.param("deny", [], ["RF-2"], "medium", "deny", id="deny-not-softened"),
    pytest.param("refer", [], [], "low", "refer", id="refer-kept"),
    pytest.param(None, ["KO-1"], [], "low", "deny", id="knock-out"),
    pytest.param("approve", ["KO-2"], [], "low", "deny", id="knock-out-beats-approve"),
]


def _view(**options):
    return RecommendationView.model_validate(a_recommendation_view(**options))


def _ids(hits):
    return [hit.id for hit in hits]


@pytest.mark.parametrize("case", KNOCKOUTS, ids=lambda c: c["id"])
def test_knockouts(case):
    assert _ids(knockouts(_view(**case["view"]))) == case["rules"]


@pytest.mark.parametrize("case", REFERS, ids=lambda c: c["id"])
def test_refer_rules(case):
    assert _ids(refer_rules(_view(**case["view"]), parse_rulebook(a_rulebook()))) == case["rules"]


def test_refer_rules_missing_fact_reason_names_the_fact():
    [hit] = refer_rules(_view(driver_age=None), parse_rulebook(a_rulebook()))

    assert "driver_age" in hit.reason


def test_knockouts_reason_names_the_licence_status():
    [hit] = knockouts(_view(license_status="revoked"))

    assert "revoked" in hit.reason


@pytest.mark.parametrize(("model", "kos", "refers", "band", "final"), DECISIONS)
def test_decide(model, kos, refers, band, final):
    assert decide(model, knockouts=kos, refers=refers, band=band) == final
