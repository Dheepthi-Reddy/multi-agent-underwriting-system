"""The gatekeeper: the only code that writes to a case's ledger.

For each step it runs the agent and checks the proposal. A valid proposal is accepted. A bad
reply or a failed check is rejected and the agent reruns once with the reasons as feedback;
a second rejection escalates. A model failure escalates at once: retries already happened
inside the LLM client. Any other exception is a bug and is not caught.
"""

from underwriting.llm import AllAttemptsFailed, InvalidLLMOutput, LLMError
from underwriting.model_config import MODEL_CONFIG_PATH, load_model_config
from underwriting.record import CaseRecord
from underwriting.schemas import (
    EnrichmentProposal,
    IntakeProposal,
    RecommendationProposal,
    RiskProposal,
)

# Runs per step: the first, then one rerun with feedback. Set in config/models.toml [retry].
MAX_RUNS = load_model_config(MODEL_CONFIG_PATH).retry.runs_per_step
MIN_LICENSING_AGE = 15


def check_intake(proposal):
    """Cross-field checks a schema cannot express. Returns reasons; empty means valid."""
    born, licensed = proposal.date_of_birth, proposal.licensed_since
    if born is None or licensed is None:
        return []
    if licensed < _years_after(born, MIN_LICENSING_AGE):
        return [
            f"licensed_since: {licensed} is less than {MIN_LICENSING_AGE} years after "
            f"date_of_birth {born}"
        ]
    return []


def _no_checks(proposal):
    return []


# Each step owns one section of the record: the proposal type it may submit, and its checks.
OWNED = {
    "intake": (IntakeProposal, check_intake),
    "enrichment": (EnrichmentProposal, _no_checks),
    "risk_scoring": (RiskProposal, _no_checks),
    "recommendation": (RecommendationProposal, _no_checks),
}


def submit(ledger, step, run_agent):
    """Run one step. Returns the accepted proposal, or None if the case was escalated."""
    if CaseRecord.from_entries(ledger.entries).status == "ESCALATED_TO_HUMAN":
        return None

    feedback = []
    for _ in range(MAX_RUNS):
        try:
            proposal = run_agent(feedback=feedback)
        except InvalidLLMOutput as error:
            reasons = [str(error)]
        except LLMError as error:
            _escalate(ledger, step, _failure_reason(step, error))
            return None
        else:
            reasons = _checks_for(step, proposal)(proposal)
            if not reasons:
                ledger.append(step=step, kind="accepted", data=proposal.model_dump())
                return proposal
        ledger.append(step=step, kind="rejected", data={"reasons": reasons})
        feedback = reasons

    _escalate(ledger, step, f"{step} rejected twice: {'; '.join(reasons)}")
    return None


def _checks_for(step, proposal):
    proposal_type, checks = OWNED.get(step, (None, None))
    if proposal_type is None or not isinstance(proposal, proposal_type):
        raise TypeError(f"step {step!r} cannot submit a {type(proposal).__name__}")
    return checks


def _failure_reason(step, error):
    if isinstance(error, AllAttemptsFailed):
        return f"{step} {error}"
    return f"{step} failed: {type(error).__name__}: {error}"


def _escalate(ledger, step, reason):
    ledger.append(step=step, kind="escalated", data={"reason": reason})


def _years_after(day, years):
    """The same date `years` later (28 February when `day` is 29 February)."""
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)
