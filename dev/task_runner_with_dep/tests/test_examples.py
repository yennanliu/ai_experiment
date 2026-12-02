"""Every example in examples.json (copied into the README) gives its expected result."""

import json
from pathlib import Path

import pytest

from runner import run

EXAMPLES = json.loads((Path(__file__).parent.parent / "examples.json").read_text())


def test_there_are_ten_examples():
    assert len(EXAMPLES) == 10


@pytest.mark.parametrize("ex", EXAMPLES, ids=[e["name"] for e in EXAMPLES])
def test_example(ex):
    assert run(ex["graph"], ex["start"]) == ex["expected"]
