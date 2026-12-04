"""Decision rules, applied by code. Knock-outs deny; refer rules refer; code never approves.

KO-1 licence suspended or revoked              -> deny, no model call
KO-2 DUI or reckless driving in the last 5 years -> deny, no model call
RF-1 licensed under the rulebook's threshold    -> refer
RF-2 a disclosure the records contradict        -> refer
RF-3 the statement looks like an injection      -> refer
RF-4 a fact is missing                          -> refer
RF-5 high band and the model proposes approve   -> refer (applied in decide)
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleHit:
    id: str
    reason: str
    fact: str | None = None


def knockouts(view):
    """The knock-out rules that fire. Unknown values never knock out: they refer (RF-4)."""
    hits = []
    status = view.facts["license_status"].value
    if status in ("suspended", "revoked"):
        hits.append(RuleHit("KO-1", f"licence {status}", "license_status"))
    majors = view.facts["major_violations_5y"].value
    if majors:
        hits.append(
            RuleHit("KO-2", f"{majors} DUI or reckless driving in 5 years", "major_violations_5y")
        )
    return hits


def refer_rules(view, rulebook):
    """The refer rules that fire on the case itself, in rule order (RF-5 needs the model)."""
    hits = []
    years = view.facts["years_licensed"].value
    threshold = rulebook.rules.refer_licensed_under_years
    if years is not None and years < threshold:
        hits.append(RuleHit("RF-1", f"licensed {years} years, under {threshold}"))
    if view.conflicts:
        fields = ", ".join(conflict.field for conflict in view.conflicts)
        hits.append(RuleHit("RF-2", f"records contradict {fields}"))
    if view.injection_suspected:
        hits.append(RuleHit("RF-3", "the statement may contain instructions"))
    missing = [fact_id for fact_id, fact in view.facts.items() if fact.status == "missing"]
    if missing:
        hits.append(RuleHit("RF-4", f"missing: {', '.join(missing)}"))
    return hits


def decide(model_decision, *, knockouts, refers, band):
    """Precedence. A knock-out denies. An approve becomes refer when a refer rule fired or
    the band is high (RF-5). Anything else stands: code never changes a decision to approve."""
    if knockouts:
        return "deny"
    if model_decision == "approve" and (refers or band == "high"):
        return "refer"
    return model_decision
