"""Views: what each agent may see, built from the case record when its step starts.

Code runs the lookups with the identifiers in the record; the view holds only the results.
A missing identifier means no lookup and a result of None, never a clean record.
"""

from underwriting.rulebook import RISK_FACTS
from underwriting.schemas import EnrichmentView, RiskFact, RiskView


def enrichment_view(record, lookups, *, as_of):
    licence = _value(record, "license_number")
    vin = _value(record, "vehicle.vin")
    claims = lookups.claims(licence) if licence else None
    return EnrichmentView(
        as_of=as_of,
        disclosed_accidents_5y=_value(record, "disclosed_accidents_5y"),
        disclosed_violations_5y=_value(record, "disclosed_violations_5y"),
        stated_vehicle_year=_value(record, "vehicle.year"),
        mvr=lookups.mvr(licence) if licence else None,
        claims=None if claims is None else list(claims),
        vehicle_record=lookups.vehicle(vin) if vin else None,
    )


def risk_view(record, *, as_of):
    """The rulebook's facts. Ages are computed here, so no date of birth reaches the model.

    A computed fact takes the status of the fact it comes from: an age from a self-reported
    date is self-reported, and a vehicle age from a disputed year is conflicting.
    """
    computed = {
        "driver_age": ("date_of_birth", lambda born: _whole_years(born, as_of)),
        "years_licensed": ("licensed_since", lambda since: _whole_years(since, as_of)),
        # Model years run ahead of the calendar: next year's model is new, not -1 years old.
        "vehicle_age": ("vehicle.year", lambda year: max(as_of.year - year, 0)),
    }
    facts = {}
    for fact_id in RISK_FACTS:
        source_id, compute = computed.get(fact_id, (fact_id, None))
        fact = record.facts.get(source_id)
        if fact is None or fact.value is None:
            facts[fact_id] = RiskFact(value=None, status="missing")
        else:
            value = compute(fact.value) if compute else fact.value
            facts[fact_id] = RiskFact(value=value, status=fact.status)
    return RiskView(as_of=as_of, facts=facts)


def _whole_years(start, end):
    """Whole years from `start` to `end`. Born on 29 February: a year older on 1 March."""
    not_yet = (end.month, end.day) < (start.month, start.day)
    return end.year - start.year - not_yet


def _value(record, fact_id):
    fact = record.facts.get(fact_id)
    return fact.value if fact else None
