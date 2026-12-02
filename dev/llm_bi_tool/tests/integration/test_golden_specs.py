"""B2: every golden expected spec validates against the sample model (no LLM)."""

import datetime as dt
from pathlib import Path

import pytest
import yaml

from llm_bi.semantic.validator import validate

ROOT = Path(__file__).resolve().parents[2]
CASES = yaml.safe_load((ROOT / "tests" / "golden" / "nl_cases.yaml").read_text())["cases"]
NOW = dt.datetime(2026, 12, 2, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))


def test_ids_are_unique():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_spec_validates(sample_model, case):
    validate(case["spec"], sample_model, now=NOW)
