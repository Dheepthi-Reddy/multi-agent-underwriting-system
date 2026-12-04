---
name: "unit-testing"
description: "TDD and unit-test standard for the multi-agent car insurance underwriting pipeline (intake, enrichment, risk scoring, recommendation, gatekeeper, ledger, views, rulebook, tracer, retry-then-escalate). Red and green commits, Arrange-Act-Assert, one assert per test, behaviour names, builders, injected fake LLMs and lookups, decision and state tables, leak and fairness tests, golden ranges for live tests, mutation check, slow/eval markers, strict xfail. Use when writing, reviewing or driving TDD on tests in this project."
---

# Arrange-Act-Assert unit testing: underwriting pipeline

The test standard for this project: four LLM-backed agents that return **proposals**, a **gatekeeper** that validates them and is the only writer to an **append-only ledger**, **views** that give each agent only its declared fields, a **rulebook** in code, a JSONL **tracer**, and **retry, then fallback, then escalate** failure handling.

Apply when writing new tests, reviewing a test diff, or driving TDD (write the next failing test, then the minimal code).

> Names in the examples (`LLMResponse`, `intake_agent`, `submit`, `Ledger`, `Tracer`, `ResilientLLM`, ...) follow `docs/DESIGN.md`. If the code has diverged, follow the code and update this file.

## The rules

1. **One behaviour per test. One assert per test.** If a test needs two asserts, it is two tests.
2. **The name is the specification.** `test_<unit>_<condition>_<expected>`. A reader must know what broke from the name alone.
3. **Arrange, Act, Assert are visibly separate.** Blank line between phases when there is more than one line of setup.
4. **Fakes over mocks for external services.** The LLM, data lookups (MVR driving record, claims history, vehicle/VIN), clock and sleep are injected as plain callables. Tests pass small deterministic fakes. No patching of module internals, no `anthropic` client in fast tests.
5. **Fast by default, slow by marker.** Anything that calls the Anthropic API is marked `slow` + `eval`. The CI gate runs `-m "not slow"` in seconds and needs no API key.
6. **Known bugs are `xfail(strict=True)` with a reason.** Never skip or delete a test to get green.
7. **Deterministic or it does not ship.** No real LLM, real time, real `sleep`, randomness or shared state in fast tests. Backoff delays and span durations come from injected fakes.
8. **Choose inputs with a technique, not by enumeration.** Equivalence partitions, boundary values, decision tables, state-transition tables and error guessing (section 8).
9. **Build test data with builders.** A test shows only the fields that matter to it; everything else comes from `tests/builders.py`. CAPS names are for true constants only; helpers are prefixed `_`.
10. **Group by unit** with section comments (`# ---------- intake_agent ----------`), fast tests first, slow tests last.
11. **A test that cannot fail is not a test.** After green, break the code on purpose once and watch the test fail (section 7).
12. **The expected answers must be unreachable from production code.** Leak and fairness tests prove no outcome is hard-coded (section 9).

---

## 1. One assert per test

Split by observable behaviour, not by line count. Each extracted field is its own test.

Good: a failure names the exact field the agent got wrong.

```python
def test_intake_agent_extracts_annual_mileage():
    reply = an_intake_reply(annual_mileage=12000)

    proposal = intake_agent(an_application(), llm=stub_llm(reply))

    assert proposal.annual_mileage == 12000

def test_intake_agent_extracts_disclosed_accident_count():
    reply = an_intake_reply(disclosed_accidents_5y=0)

    proposal = intake_agent(an_application(), llm=stub_llm(reply))

    assert proposal.disclosed_accidents_5y == 0

def test_intake_agent_records_token_usage_from_llm():
    assert intake_agent(an_application(), llm=stub_llm(an_intake_reply(), input_tokens=100)).input_tokens == 100
```

Bad: one test, many asserts. The first failure hides the rest.

```python
def test_intake_agent():
    proposal = intake_agent(an_application(), llm=stub_llm(an_intake_reply()))
    assert proposal.annual_mileage == 12000
    assert proposal.disclosed_accidents_5y == 0
    assert proposal.input_tokens == 100
```

### Allowed ways to keep one assert

- **Compare a whole value** when the behaviour is the whole value: `assert [s.agent for s in tracer.agent_spans] == ["intake", "enrichment", "risk_scoring", "recommendation"]`.
- **Project then compare**: `assert [s.attempt for s in tracer.spans if s.agent == "risk_scoring"] == [1, 2, 3, 4]`.
- **Set membership** for order-independent results: `assert set(proposal.conflicting_fields) == {"disclosed_accidents_5y"}`.
- **Range membership** for live results: `assert score in range(70, 101)`.
- **Parametrize** to run one assert over many rows (section 8).

### Exception and "must not be called" tests

`pytest.raises` counts as the assert. Bad LLM output must raise, never pass through:

```python
def test_intake_agent_malformed_json_raises_invalid_llm_output():
    with pytest.raises(InvalidLLMOutput):
        intake_agent(an_application(), llm=stub_llm("Sure! Here is the applicant: {age: 32"))
```

A gatekeeper rejection is a return value, not an exception, so test its fields:

```python
def test_submit_risk_weight_above_allowed_range_is_rejected():
    proposal = a_risk_proposal(factors=[a_factor("F-DUI", weight=50)])

    result = submit(a_ledger_after_enrichment(), RULEBOOK, "risk_scoring", proposal)

    assert result.committed is False
```

For "dependency is never called", use an exploding fake. Knock-out rules live in code, so the LLM is not consulted when a rule already decides:

```python
def test_recommendation_agent_suspended_license_does_not_call_llm():
    llm = exploding_llm("LLM should not be called when KO-1 (suspended licence) has fired")

    recommendation_agent(a_recommendation_view(fired_rules=["KO-1"]), llm=llm)  # raises if called
```

Pair it with a separate test for the return value (`test_recommendation_agent_suspended_license_denies_with_reason_code`). Never fold both into one test.

## 2. Names

Pattern: `test_<unit>_<condition>_<expected>`. Use underwriting words, not implementation words.

| Good | Why it works |
|---|---|
| `test_enrichment_agent_at_fault_claim_not_disclosed_flags_conflict` | the business rule is readable from the name |
| `test_enrichment_dui_in_mvr_counts_as_major_violation` | domain classification named |
| `test_apply_precedence_high_band_llm_approve_becomes_refer` | states the guardrail and the wrong alternative |
| `test_submit_risk_cites_unknown_fact_id_is_rejected` | gatekeeper check and outcome both named |
| `test_resilient_llm_two_timeouts_then_success_returns_response` | recovery path |
| `test_pipeline_risk_scoring_times_out_every_attempt_escalates_to_human` | end-to-end failure contract |
| `test_tracer_span_input_masks_license_number` | names the PII leak that must not happen |
| `test_pipeline_renamed_applicant_gets_same_decision` | names the fairness property |

| Weak | Better |
|---|---|
| `test_intake_works` | `test_intake_agent_extracts_vehicle_year` |
| `test_retry` | `test_resilient_llm_timeout_every_attempt_raises_all_attempts_failed` |
| `test_guardrails` | `test_apply_precedence_conflicting_fact_turns_approve_into_refer` |
| `test_trace_ok` | `test_tracer_span_duration_ms_comes_from_injected_clock` |

Rules of thumb:
- If the name needs "and", split the test.
- The name must still be true if the prompt or the model is changed.
- `pytest --collect-only -q` read aloud should sound like the underwriting rulebook.

## 3. Visible AAA

Multi-step tests: blank line between Arrange, Act and Assert.

```python
def test_pipeline_committed_risk_score_lands_in_case_record():
    llm = scripted_llm(replies_for("case_b"))
    tracer = Tracer(clock=_fake_clock())

    case = run_case(an_application("case_b"), llm=llm, lookups=lookups_for("case_b"), tracer=tracer)

    assert case.score == 95
```

Pure function with inline input: one line is fine.

```python
def test_years_licensed_counts_whole_years_to_as_of_date():
    assert years_licensed(licensed_on=date(2004, 6, 1), as_of=date(2026, 12, 3)) == 22
```

If Arrange grows past about 5 lines, add a builder or a `_helper`. No `if`, `for`, `while` or `try` in test bodies.

## 4. Builders and fakes

### Builders (`tests/builders.py`)

A builder returns a complete, valid object with sensible defaults; the test overrides only what it is about. When a field is added to a schema, only the builder changes.

```python
def an_application(case: str = "case_a", **overrides) -> dict:
    """A raw application. Defaults to mock case A (clean, 40 years old, 22 years licensed)."""
    return {**MOCK_APPLICATIONS[case], **overrides}

def an_intake_reply(**overrides) -> str:
    """The JSON a careful model returns for case A, with fields overridden."""
    return json.dumps({**CASE_A_INTAKE, **overrides})

def a_factor(factor_id: str, weight: int, cites: tuple[str, ...] = ("f-001",)) -> dict:
    return {"factor_id": factor_id, "weight": weight, "cited_fact_ids": list(cites)}
```

Name builders `a_...` / `an_...` so a test reads as a sentence: `a_risk_proposal(factors=[a_factor("F-DUI", weight=35)])`.

### Fakes

Production code takes its dependencies as arguments: `llm`, `lookups`, `clock`, `sleep`. Tests pass tiny deterministic fakes.

**Fakes live in `src/underwriting/llm/fake.py`** (`stub_llm`, `scripted_llm`, `FlakyLLM`, `exploding_llm`, and in Stage 11 the fault injector the demo script uses). They are tested by `tests/llm/test_fake.py`, including the sanity tests that prove each fake really produces the failure a feature must absorb. Only tests and the demo script import `underwriting.llm.fake`; agents, the gatekeeper and the pipeline never do (an architecture test enforces it). `fake.py` is not re-exported from `underwriting.llm`.

| Kind | Purpose | Example in this project |
|---|---|---|
| **Stub** | fixed return | `stub_llm(an_intake_reply())` returns one `LLMResponse` |
| **Scripted fake** | different reply per call, in order | `scripted_llm(replies_for("case_b"))` for the full pipeline |
| **Flaky fake** | fault injection | `FlakyLLM(fail_times=2, error=LLMTimeout, then=a_risk_reply())` |
| **Spy** | records calls for one assert | sleep spy that records backoff delays; LLM spy that records prompts |
| **Exploding fake** | proves a call never happens | LLM that raises `AssertionError` with a reason |
| **Fake lookup** | deterministic external data | `lookups_for("case_c")`: claims history returns one at-fault claim from 2024 |

```python
def stub_llm(text, input_tokens=100, output_tokens=20, model="fake"):
    def llm(system, prompt):
        return LLMResponse(text=text, input_tokens=input_tokens, output_tokens=output_tokens, model=model)
    return llm

def scripted_llm(texts):
    replies = iter(texts)
    def llm(system, prompt):
        return LLMResponse(text=next(replies), input_tokens=100, output_tokens=20, model="fake")
    return llm

class FlakyLLM:
    """Raises `error` for the first `fail_times` calls, then returns `then`."""
    def __init__(self, fail_times, error, then, model="fake-primary"):
        self.fail_times, self.error, self.then, self.model, self.calls = fail_times, error, then, model, 0

    def __call__(self, system, prompt):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error("simulated timeout")
        return LLMResponse(text=self.then, input_tokens=100, output_tokens=20, model=self.model)
```

Spy on sleep, so backoff is tested without waiting:

```python
def test_resilient_llm_backs_off_exponentially():
    delays = []
    flaky = FlakyLLM(fail_times=2, error=LLMTimeout, then=a_risk_reply())
    llm = ResilientLLM(primary=flaky, fallback=exploding_llm("fallback must not be called"), attempts=3, base_delay=0.5, sleep=delays.append)

    llm("system", "prompt")

    assert delays == [0.5, 1.0]
```

**Prove the fake reproduces the real problem.** When a test claims a feature handles failure Y, add a sanity test that shows Y happens without the feature:

```python
def test_flaky_llm_raises_timeout_on_first_call():
    # Sanity check of the fixture: this is the failure ResilientLLM must absorb.
    with pytest.raises(LLMTimeout):
        FlakyLLM(fail_times=1, error=LLMTimeout, then=a_risk_reply())("s", "p")
```

Comment above fixture data *why* it produces the outcome ("claims lookup returns an at-fault claim from 2024 but the application disclosed 0 accidents, so enrichment must flag a conflict and RF-2 must refer").

**Faults are injected from outside.** Production code never checks a case ID. Tests inject faults through fakes; the demo script (`--simulate-timeout CASE-ID`) wraps the LLM client in a fault injector before calling `run_case`.

Use `unittest.mock.patch` only for code you cannot change to accept injection.

## 5. Fast vs slow markers and golden expectations

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "--strict-markers"
markers = [
    "slow: calls a real external resource (deselect with -m 'not slow')",
    "eval: calls the paid Anthropic API; skipped when ANTHROPIC_API_KEY is not set",
]
```

Each agent gets one slow twin against the real model, prefixed `test_real_`. This is the lab's "confirm it produces reasonable output" test; fake-LLM tests only prove our code.

### Golden expectations (`golden/expectations.toml`)

The model picks factors and weights, so a live score varies between runs. Live tests assert **properties, ranges and sets**, never exact numbers or wording. Expectations are worked out by hand from `config/rulebook.toml` and live only here:

```toml
[case_b]
decision = "deny"
score_range = [70, 100]          # minimum and maximum of each applicable factor's weight range, capped at 100
expected_factors = ["F-AGE-UNDER-25", "F-DUI", "F-AT-FAULT", "F-HIGH-PERFORMANCE"]
must_fire = []
must_not_fire = ["KO-1"]

[case_c]
decision = "refer"
must_fire = ["RF-2"]
expected_factors = ["F-AT-FAULT", "F-DISCLOSURE-CONFLICT"]
```

```python
@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
def test_real_risk_scoring_agent_case_b_score_within_golden_range(real_case_b_score):
    low, high = GOLDEN["case_b"]["score_range"]

    assert real_case_b_score in range(low, high + 1)
```

- If a case's score range crosses a band edge **and** its decision depends on the band, the case is ambiguous: change the facts until the whole range sits in one band, and test the edge itself at unit level.
- Expected factors are compared as sets; extraction facts that are unambiguous (mileage, accident count) may be compared exactly.
- `real_llm` and its derived results are `scope="module"` fixtures, so several asserts over one answer cost one API call.
- When a live run surprises you, keep it: save the model replies from that run's ledger as a regression fixture, replay them through the fake LLM in a fast test, and commit that test red before the fix.
- CI: the fast job runs `pytest -m "not slow"` (the gate, no secrets); the slow job runs `pytest -m slow -rs` (skips visibly without a key).

## 6. Strict xfail for documented known issues

```python
@pytest.mark.xfail(strict=True, reason="UW-12: enrichment does not yet treat reckless driving as a major violation")
def test_enrichment_reckless_driving_counts_as_major_violation():
    assert count_major_violations(an_mvr(violations=["reckless driving"])) == 1
```

- Assert the **desired** behaviour, not the current bug.
- `strict=True` turns an unexpected pass into a failure, forcing marker removal once fixed.
- `skip` is only for a missing environment (no API key), never for a known bug.

## 7. Determinism, isolation and checking the test itself

- No real LLM, network, `time.time()`, `time.sleep()` or randomness in fast tests. Inject `clock` and `sleep`.
- Each test builds its own `Ledger` and `Tracer`; ledger and trace files go in `tmp_path`.
- Money and floats: `pytest.approx(...)`, never `==` (cost per case, durations).
- Tests must pass in any order.

```python
def _fake_clock(times=(0.0, 0.25)):
    ticks = iter(times)
    return lambda: next(ticks)

def test_tracer_span_duration_ms_comes_from_injected_clock():
    tracer = Tracer(clock=_fake_clock((10.0, 10.25)))

    with tracer.span("CASE-001", "intake", attempt=1, input={"applicant_id": "A-1"}) as span:
        span.record_output({"ok": True}, input_tokens=100, output_tokens=20, model="fake")

    assert tracer.spans[0].duration_ms == pytest.approx(250)
```

### Mutation check: break the code on purpose

After a test goes green, make one deliberate change to the code it covers and run the test again. It must fail. Then undo the change.

| Code under test | Mutation to try |
|---|---|
| Band boundary `score >= 70` | change to `score > 70` |
| Weight range check | widen the range by 1 |
| Precedence | swap the order of the knock-out and refer checks |
| Retry loop | change `attempts` from 3 to 2 |
| Masking | return the identifier unmasked |

If the test still passes, it is not testing what its name says: fix the test, not the code. Do this once per test; it is not committed.

## 8. Choosing inputs: the checklist per unit

Techniques: **equivalence partitions** (one test per class that behaves the same, e.g. `verified` / `self_reported` / `conflicting` / `missing` facts), **boundary values** (just below, on, just above every threshold), **decision tables** (one row per combination of conditions), **state-transition tables** (one row per path through a sequence), and **error guessing** (empty strings, numbers as words, wrong casing, extra keys, invented IDs).

**Every LLM-backed agent** (`intake_agent`, `enrichment_agent`, `risk_scoring_agent`, `recommendation_agent`):

- [ ] happy path, one extracted field per test
- [ ] token usage copied from `LLMResponse` onto the proposal
- [ ] malformed JSON raises `InvalidLLMOutput`
- [ ] JSON with a missing required key raises `InvalidLLMOutput`
- [ ] JSON wrapped in prose or code fences is handled as designed (parsed or rejected, one test)
- [ ] `feedback` from a rejected proposal appears in the prompt (spy)
- [ ] the prompt contains the input it needs (spy), and no name, licence number, VIN or address unless it is intake
- [ ] input not mutated

**Agent-specific:**

- [ ] intake: missing licence number, DOB or vehicle → listed in `missing_fields`, not invented; instructions hidden in the free text → `injection_suspected` is true
- [ ] enrichment: code runs all three lookups with the licence number and VIN; at-fault claim not disclosed → conflict; MVR violation not disclosed → conflict; DUI counted as major; a lookup returning nothing → empty findings, no crash
- [ ] risk scoring: proposal lists factors with weights and cited fact IDs
- [ ] recommendation: decision not in `{approve, deny, refer}` raises; KO-1 fired → `deny` with `LICENSE_SUSPENDED`, without calling the LLM

**Views:**

- [ ] each view exposes only its declared fields
- [ ] no view after intake contains name, DOB, licence number, VIN or address

**Gatekeeper (`submit`) and ledger:**

- [ ] valid proposal is committed and appended to the ledger
- [ ] proposal for a section the agent doesn't own is rejected
- [ ] schema, range and cross-field failures are rejected (e.g. years licensed greater than age minus 15)
- [ ] risk: unknown factor ID, weight outside its allowed range, or unknown cited fact ID → rejected
- [ ] rejected proposal is logged in the ledger and never applied
- [ ] the ledger is append-only; the case record rebuilt from it matches the committed proposals

**Rulebook (code):**

- [ ] score is the sum of accepted weights, capped at 100 (boundary: 99, 100, 101 before the cap)
- [ ] band boundaries: 39 low, 40 medium, 69 medium, 70 high (parametrize)
- [ ] each rule fires on its condition and not just outside it: KO-1, RF-1 (licensed 364 vs 365 days), RF-2, RF-3, RF-4, RF-5

**Precedence: decision table** (`apply_precedence`; one parametrized test, one row per line, `ids=` from the first column):

| id | Knock-out fired | Refer rule fired | Band | LLM proposes | Decision |
|---|---|---|---|---|---|
| `knockout-beats-approve` | KO-1 | none | low | (not called) | deny |
| `knockout-beats-refer-rule` | KO-1 | RF-2 | low | (not called) | deny |
| `refer-rule-beats-approve` | none | RF-2 | low | approve | refer |
| `refer-rule-keeps-deny` | none | RF-2 | high | deny | deny |
| `high-band-approve-becomes-refer` | none | none | high | approve | refer |
| `medium-band-approve-stays` | none | none | medium | approve | approve |
| `low-band-approve-stays` | none | none | low | approve | approve |
| `llm-refer-stays-refer` | none | none | low | refer | refer |
| `high-band-deny-stays` | none | none | high | deny | deny |

Code never changes a decision *to* approve: no row may turn refer or deny into approve.

**ResilientLLM and escalation: state-transition table** (one test per row, fake clock, no sleeping):

| Path | Expected |
|---|---|
| Primary answers first time | 1 call; response from the primary; fallback never called (exploding fake) |
| Primary times out twice, then answers | 3 calls; delays `[0.5, 1.0]`; response from the primary |
| Primary fails 3 times, fallback answers | 4 attempts; response reports the fallback model; `fallback_used` is true |
| Primary fails 3 times, fallback fails | raises `AllAttemptsFailed` listing all 4 attempts |
| Request rejected (400/401/403/404) | 1 call; no retry; no fallback; raised |
| Gatekeeper rejects once, then valid | agent reruns with the reasons in `feedback`; proposal committed |
| Gatekeeper rejects twice | step fails; case escalated |
| Risk scoring raises `AllAttemptsFailed` in the pipeline | `status == ESCALATED_TO_HUMAN`; `recommendation is None`; reason names the step; recommendation agent not called; `run_case` returns normally |

(Each "Expected" cell with several facts is several tests, one assert each.)

**Orchestrator (`run_case`):**

- [ ] each step's committed proposal lands in its section of the record
- [ ] agents never receive the record or the ledger
- [ ] raw application not mutated

**Tracer:**

- [ ] attempt span has case id, agent, attempt, model, fallback_used, duration, input, output, input/output tokens, cost, status
- [ ] one roll-up span per agent with total duration, tokens and cost
- [ ] failed attempt recorded with `status="error"` and the error type
- [ ] identifiers masked in span input: name, DOB, licence number, VIN and address
- [ ] cost uses the configured price of the model that answered
- [ ] JSONL file has one valid JSON object per line

**Mock data guards:** every mock application has the required fields; the three expected decisions (approve, deny, refer) are all present in the golden file; every applicant has an entry in the mock lookups.

## 9. Leak and fairness tests

The expected outcome of every mock case is known, so the pipeline must be unable to use it. These tests live in `tests/test_leaks.py` and `tests/test_fairness.py`.

**Leak scans:**

- [ ] no file under `src/` or `prompts/` contains a mock case ID (`CASE-A`, `CASE-B`, `CASE-C`) or an applicant name from the mock data
- [ ] nothing under `src/` imports or opens anything under `tests/` or `golden/`
- [ ] no branch in `src/` depends on which case is running; faults come from injected fakes or the demo script's wrapper
- [ ] prompts receive rule values from the rulebook at run time, not pasted into prompt text

**Fairness and invariance:**

- [ ] **renaming:** changing the applicant's name does not change the decision or the score
- [ ] **reordering:** shuffling the keys of the application does not change the outcome
- [ ] **run order:** running A, B, C and then C, B, A gives each case the same outcome
- [ ] **schema:** models reject unknown fields, and no schema, view or fact has a gender field
- [ ] **citations:** a rationale cites only fact IDs and rule IDs that exist in the record

```python
def test_pipeline_renamed_applicant_gets_same_decision():
    original = run_case(an_application("case_c"), llm=scripted_llm(replies_for("case_c")), lookups=lookups_for("case_c"))

    renamed = run_case(an_application("case_c", name="Jordan Fairweather"), llm=scripted_llm(replies_for("case_c")),
                       lookups=lookups_for("case_c"))

    assert renamed.recommendation["decision"] == original.recommendation["decision"]
```

## 10. File layout

```
golden/
  expectations.toml           # decision, score_range, expected_factors, must_fire per mock case (never read by src/)
src/underwriting/llm/
  fake.py                     # stub_llm, scripted_llm, FlakyLLM, exploding_llm (+ fault injector in Stage 11)
tests/
  conftest.py                 # pytest fixtures: tracer, fake clock, tmp ledger, real_llm (module scope)
  fixtures/llm/<case>/<step>.json   # saved model replies, replayed through scripted_llm
  builders.py                 # an_application, an_intake_reply, a_risk_proposal, a_factor, lookups_for, ...
  agents/
    test_intake.py
    test_enrichment.py
    test_risk_scoring.py
    test_recommendation.py
  llm/
    test_fake.py              # the fakes behave as every other test assumes
    test_resilient.py         # the state-transition table
    test_anthropic_adapter.py # fake SDK client
    test_settings.py          # models.toml validation at startup
  test_views.py
  test_gatekeeper.py
  test_ledger.py
  test_rulebook.py            # bands, rules, the precedence decision table
  test_tracing.py
  test_pipeline.py
  test_leaks.py
  test_fairness.py
  test_mock_applications.py   # data guards
```

Inside each file:

```python
imports

CAPS_CONSTANTS = ...              # true constants only, e.g. RULEBOOK, GOLDEN

def _helper(...): ...

# ---------- intake_agent: happy path ----------
# ---------- intake_agent: invalid LLM output ----------
# ---------- real model (slow) ----------
```

## Review checklist

When reviewing a test diff, flag:

1. More than one `assert` (suggest the split, with names).
2. Name lacks condition or expected outcome, or contains "and" / "works" / "correct".
3. No visible phase separation in a multi-step test.
4. `patch()` of internals or a real `anthropic` client where an injected fake would do.
5. Real API call without `slow` + `eval` + `skipif` on the key.
6. Real `time.sleep` / `time.time` in a fast test.
7. `skip` used for a known bug; `xfail` without `strict=True` or reason.
8. A live test asserting exact wording or an exact score instead of a golden range or set.
9. Unmasked PII (names, DOB, licence numbers, VINs, addresses) in test output or trace assertions that would encourage logging it.
10. Missing rows from the section 8 tables; parametrize without `ids`; logic in test bodies.
11. A test that would still pass with the implementation deleted or mutated.
12. Full test data written inline where a builder would show only the field that matters.
13. A case ID, applicant name or expected outcome appearing anywhere under `src/` or `prompts/`.

## TDD loop with this skill

One cycle covers one behaviour. If you can't name it in one sentence, split it.

1. **Name it.** Pick the next behaviour from section 8 or 9 and write its name in `test_<unit>_<condition>_<expected>` form. If you can't, the behaviour is unclear: go back to `docs/DESIGN.md`.
2. **Red.** Write only the test: Arrange / Act / one Assert, using builders and fakes.
3. **Read the failure.** Run `pytest path/to/test_file.py::test_name -x`. It must fail because the behaviour is missing. A typo, a bad import in the test or a broken fixture does not count (an `ImportError` or `NameError` counts only for the first test of a new unit).
4. **Commit red.** `git commit -m "test(<area>): <behaviour> (red)"`. Do not push a red commit.
5. **Green.** Write the least code that passes. No extra branches, no options nobody asked for.
6. **Run everything.** `pytest -m "not slow" -q` and `ruff check .` both pass.
7. **Mutation check.** Break the code once (section 7); the test must fail; undo.
8. **Commit green.** `git commit -m "feat(<area>): <behaviour> (green)"`.
9. **Refactor** only with tests green before and after: `git commit -m "refactor(<area>): <what changed>"`.
10. **Push** only when the branch head is green; CI must pass on every pushed head.
11. When the agent is done, add one `test_real_` slow twin that checks the golden expectations.

Never write implementation before a failing test exists for it, never combine red and green in one commit, and never weaken or delete a test to get green (if the test is wrong, say why in the commit message).

### Coaching mode (this project)

The learner types every line unless they say "write it for me", and makes every commit; the coach suggests the red, green and refactor commit messages. For each test: explain what behaviour it pins down and why it matters to an underwriter, have the learner predict the failure before running it, then explain each line of the minimal implementation. Never run auto mode; never commit or push.
