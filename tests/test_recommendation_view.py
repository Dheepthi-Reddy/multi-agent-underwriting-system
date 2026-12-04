"""recommendation_view: the risk result, the facts with their statuses, conflicts and flags."""

from datetime import UTC, date, datetime

import pytest

from tests.builders import (
    a_conflict,
    a_risk_proposal,
    an_enrichment_proposal,
    an_intake_proposal,
)
from underwriting.ledger import Ledger
from underwriting.record import CaseRecord
from underwriting.rulebook import RISK_FACTS
from underwriting.views import recommendation_view

AS_OF = date(2026, 12, 1)
SECRETS = ["Sam Lee", "D1234567", "4T1B11HK5MU000001", "1986-05-14", "2004-06-01"]
YOUNG_DRIVER = {"factor": "young_driver", "weight": 20, "cites": ["driver_age"], "reason": "22."}


def _view(intake=None, enrichment=None, risk=None, scored=True):
    ledger = Ledger("CASE-T", clock=lambda: datetime(2026, 12, 1, tzinfo=UTC))
    ledger.append(step="intake", kind="accepted", data=an_intake_proposal(**(intake or {})))
    ledger.append(
        step="enrichment", kind="accepted", data=an_enrichment_proposal(**(enrichment or {}))
    )
    if scored:
        ledger.append(step="risk_scoring", kind="accepted", data=a_risk_proposal(**(risk or {})))
    return recommendation_view(CaseRecord.from_entries(ledger.entries), as_of=AS_OF)


def test_recommendation_view_facts_are_the_risk_facts_and_licence_status():
    assert set(_view().facts) == {*RISK_FACTS, "license_status"}


def test_recommendation_view_licence_status_is_verified():
    fact = _view(enrichment={"license_status": "suspended"}).facts["license_status"]

    assert (fact.value, fact.status) == ("suspended", "verified")


def test_recommendation_view_carries_the_score_and_band():
    view = _view(risk={"score": 45, "band": "medium"})

    assert (view.score, view.band) == (45, "medium")


def test_recommendation_view_before_risk_scoring_has_no_score():
    # A knocked-out case skips risk scoring: unknown, never a score of 0.
    view = _view(enrichment={"major_violations_5y": 1}, scored=False)

    assert (view.score, view.band, view.factors) == (None, None, [])


def test_recommendation_view_carries_the_factors():
    view = _view(risk={"factors": [YOUNG_DRIVER], "score": 20})

    assert [factor.factor for factor in view.factors] == ["young_driver"]


def test_recommendation_view_carries_the_conflicts():
    view = _view(enrichment={"conflicts": [a_conflict()]})

    assert [conflict.field for conflict in view.conflicts] == ["disclosed_accidents_5y"]


def test_recommendation_view_carries_the_injection_flag():
    assert _view(intake={"injection_suspected": True}).injection_suspected is True


@pytest.mark.parametrize("secret", SECRETS)
def test_recommendation_view_contains_no_identifier_or_date(secret):
    assert secret not in _view().model_dump_json()
