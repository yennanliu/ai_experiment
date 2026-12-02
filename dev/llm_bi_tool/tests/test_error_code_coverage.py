"""Every error code the backend can return must be exercised by a test (tech design §13).

Codes are listed in contract/error_codes.json. Each stage maps to the test
module that owns it; the code must appear there as a string literal. Stages
whose module doesn't exist yet are reported as pending so later stages
(B3–B7) pick them up.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODES = json.loads((ROOT / "contract" / "error_codes.json").read_text())["codes"]

OWNERS = {
    "validate": ["tests/unit/test_validator.py"],
    "guard": ["tests/unit/test_guard.py", "tests/integration/test_executor.py"],
    "execute": ["tests/integration/test_executor.py"],
    "compile": ["tests/integration/test_query_service.py"],
    "check": ["tests/unit/test_checks.py"],
    "store": ["tests/unit/test_versions.py", "tests/api/test_api.py"],
    "request": ["tests/api/test_api.py"],
    "llm": ["tests/unit/test_orchestrator.py", "tests/api/test_chat.py"],
}


@pytest.mark.parametrize("stage", sorted(OWNERS))
def test_every_code_of_stage_is_tested(stage):
    text = "\n".join((ROOT / p).read_text() for p in OWNERS[stage])
    missing = [c["code"] for c in CODES if c["stage"] == stage and f'"{c["code"]}"' not in text]
    assert not missing, f"untested {stage} codes: {missing}"
