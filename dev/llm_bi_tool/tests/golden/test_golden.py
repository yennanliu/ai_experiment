"""B7 golden set against the real LLM (opt-in: `uv run pytest -m llm tests/golden`).

Needs LLM_API_KEY (or ANTHROPIC_API_KEY) and the network; never runs in CI.
For each case the orchestrator's prompt and schema go to the real model; the
returned intent must match, and for query intents the returned spec, normalized
by the validator (aliases resolved, dates absolute), must equal the expected
one. Writes doc/golden_results.md.
"""

import copy
import datetime as dt
import os
from pathlib import Path

import pytest
import yaml

from llm_bi.nl.actions import parse_action, to_query_spec
from llm_bi.nl.llm_client import AnthropicClient
from llm_bi.nl.prompt import action_schema, build_messages, build_system
from llm_bi.semantic.validator import ValidationFailed, validate
from llm_bi.settings import DEFAULT_MODEL
from tests.store_helpers import AOV, REVENUE, doc

pytestmark = pytest.mark.llm

ROOT = Path(__file__).resolve().parents[2]
CASES = yaml.safe_load((ROOT / "tests" / "golden" / "nl_cases.yaml").read_text())["cases"]
NOW = dt.datetime(2026, 12, 2, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))
REPORT = {"id": 1, "name": "Sales Overview", "version": 3, "current_version": 3, "doc": doc(charts=[REVENUE, AOV])}
RESULTS: list[tuple[str, bool, str]] = []


@pytest.fixture(scope="module")
def llm():
    key = os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        pytest.skip("set LLM_API_KEY to run the golden set against the real model")
    return AnthropicClient(model=os.environ.get("LLM_MODEL", DEFAULT_MODEL), api_key=key)


def normalized(spec, model):
    try:
        return validate(spec, model, NOW).to_spec_dict()
    except ValidationFailed as exc:
        return {"invalid": [e.code for e in exc.errors]}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(case, llm, sample_model):
    report = copy.deepcopy(REPORT) if case.get("context") == "sales_overview" else None
    chart = next((c for c in report["doc"]["charts"] if c["id"] == case.get("chart")), None) if report else None
    raw = llm.complete(build_system(sample_model, NOW), build_messages(case["question"], report=report, chart=chart, history=[]),
                       action_schema(sample_model))
    act = parse_action(raw)
    ok = act.intent == case["intent"]
    detail = f"intent {act.intent}"
    if ok and case["spec"] is not None:
        got = normalized(to_query_spec(act.query_spec) if act.query_spec else {}, sample_model)
        # also_ok: other readings of an ambiguous question that are just as right
        ok = any(got == normalized(s, sample_model) for s in [case["spec"], *case.get("also_ok", [])])
        detail += f", spec {'matches' if ok else got}"
    RESULTS.append((case["id"], ok, detail))
    assert ok, detail


def teardown_module():
    if not RESULTS:
        return
    passed = sum(ok for _, ok, _ in RESULTS)
    lines = [
        "# Golden NL results", "",
        f"Model `{os.environ.get('LLM_MODEL', DEFAULT_MODEL)}`, {dt.date.today().isoformat()}: "
        f"**{passed}/{len(RESULTS)} ({passed / len(RESULTS):.0%})** expected intent and spec. Target ≥ 90%.", "",
        "| Case | Result | Detail |", "|---|---|---|",
        *[f"| {cid} | {'✅' if ok else '❌'} | {detail} |" for cid, ok, detail in RESULTS],
    ]
    (ROOT / "doc" / "golden_results.md").write_text("\n".join(lines) + "\n")
