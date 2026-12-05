"""Recommendation: knock-outs deny in code; otherwise the model proposes and code decides.

A knock-out (KO-1, KO-2) denies with no model call. Otherwise the model sees the risk result,
the facts with their statuses, the conflicts and the refer rules that fired, and proposes
approve, deny or refer with a rationale citing fact and rule ids. Code checks every cite, then
applies precedence (rules.decide): an approve becomes refer when a refer rule fired or the
band is high. Code never changes a decision to approve.
"""

from underwriting.agents.replies import parse_reply, with_feedback
from underwriting.llm import InvalidLLMOutput
from underwriting.prompts import PROMPTS
from underwriting.rules import decide, knockouts, refer_rules
from underwriting.schemas import RecommendationProposal, RecommendationReply, RecommendationView

SYSTEM_PROMPT = PROMPTS.recommendation.system  # config/prompts.toml


def recommendation_agent(view, *, llm, rulebook, feedback=()):
    """At most one model call. Returns the decision, the rules that fired and the rationale."""
    view = RecommendationView.model_validate(view)
    kos = knockouts(view)
    if kos:
        return RecommendationProposal(
            decision="deny",
            model_decision=None,
            rules=[hit.id for hit in kos],
            rationale="; ".join(f"{hit.id}: {hit.reason}" for hit in kos),
            cites=[hit.fact for hit in kos],
            input_tokens=0,
            output_tokens=0,
            model=None,
        )

    if view.score is None:
        raise ValueError("no risk score and no knock-out fired: risk scoring must run first")
    refers = refer_rules(view, rulebook)
    response = llm(SYSTEM_PROMPT, with_feedback(_case(view, refers), feedback))
    reply = parse_reply(response.text, RecommendationReply)
    _check_cites(reply, view, {hit.id for hit in refers})

    rules = [hit.id for hit in refers]
    if reply.decision == "approve" and view.band == "high":
        rules.append("RF-5")
    return RecommendationProposal(
        decision=decide(reply.decision, knockouts=[], refers=rules, band=view.band),
        model_decision=reply.decision,
        rules=rules,
        rationale=reply.rationale,
        cites=reply.cites,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        model=response.model,
    )


def _case(view, refers):
    rules = "\n".join(f"- {hit.id}: {hit.reason}" for hit in refers) or "(none)"
    return f"<case>\n{view.model_dump_json(indent=2)}\n</case>\n<rules>\n{rules}\n</rules>"


def _check_cites(reply, view, fired):
    # A conflict's field (e.g. disclosed_accidents_5y) is a fact in the case too.
    facts = set(view.facts) | {conflict.field for conflict in view.conflicts}
    errors = [
        f"cites: {cite} is not a fact in the case or a rule that fired"
        for cite in reply.cites
        if cite not in facts and cite not in fired
    ]
    if reply.decision == "deny" and not any(cite in facts for cite in reply.cites):
        errors.append("cites: a deny must cite at least one fact")
    if errors:
        raise InvalidLLMOutput("; ".join(errors))
