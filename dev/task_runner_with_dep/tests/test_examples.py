"""Every example in examples.json (copied into the README) gives its expected result in every mode."""

import json
from pathlib import Path

import pytest

from runner import count_paths, list_paths, run, shortest_path

EXAMPLES = json.loads((Path(__file__).parent.parent / "examples.json").read_text())
IDS = [e["name"] for e in EXAMPLES]


def test_at_least_ten_examples():
    assert len(EXAMPLES) >= 10


@pytest.mark.parametrize("ex", EXAMPLES, ids=IDS)
def test_all(ex):
    assert run(ex["graph"], ex["start"]) == ex["all"]


@pytest.mark.parametrize("ex", EXAMPLES, ids=IDS)
def test_shortest(ex):
    assert shortest_path(ex["graph"], ex["start"], ex["end"]) == ex["shortest"]


@pytest.mark.parametrize("ex", EXAMPLES, ids=IDS)
def test_count(ex):
    assert count_paths(ex["graph"], ex["start"], ex["end"]) == ex["count"]


@pytest.mark.parametrize("ex", EXAMPLES, ids=IDS)
def test_paths(ex):
    assert list_paths(ex["graph"], ex["start"], ex["end"]) == ex["paths"]


@pytest.mark.parametrize("ex", EXAMPLES, ids=IDS)
def test_example_is_consistent(ex):
    """The hand-written expectations agree with each other."""
    if ex["paths"] is False:
        assert ex["count"] is False
    else:
        assert ex["count"] == len(ex["paths"])
        if ex["paths"]:
            assert len(ex["shortest"]) == min(len(p) for p in ex["paths"])
