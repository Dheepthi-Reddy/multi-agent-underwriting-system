"""intake_agent with a stubbed model: one call in, a proposal out, nothing written."""

from tests.builders import a_vehicle, an_application, an_intake_reply
from underwriting.agents.intake import intake_agent
from underwriting.llm.fake import stub_llm

# Each test overrides a field with a value that differs from the builder's default,
# so a hard-coded or default value cannot pass by accident.


# ---------- intake_agent: happy path ----------


def test_intake_agent_extracts_annual_mileage():
    llm = stub_llm(an_intake_reply(annual_mileage=18500))

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.annual_mileage == 18500


def test_intake_agent_extracts_disclosed_accident_count():
    llm = stub_llm(an_intake_reply(disclosed_accidents_5y=2))

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.disclosed_accidents_5y == 2


def test_intake_agent_extracts_vehicle_year():
    llm = stub_llm(an_intake_reply(vehicle=a_vehicle(year=2019)))

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.vehicle.year == 2019


def test_intake_agent_records_token_usage_from_llm():
    llm = stub_llm(an_intake_reply(), input_tokens=321)

    proposal = intake_agent(an_application(), llm=llm)

    assert proposal.input_tokens == 321
