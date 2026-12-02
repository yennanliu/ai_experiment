"""B2: the Pydantic QuerySpec and the contract's query_spec.json agree."""

import json
from pathlib import Path

import pytest
import yaml

from llm_bi.semantic.spec import QuerySpec

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contract"
SCHEMA = json.loads((CONTRACT / "schemas" / "query_spec.json").read_text())


def contract_specs():
    """Every query spec appearing anywhere in the contract examples."""
    found = []

    def walk(node, where):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("spec", "query_spec") and isinstance(value, dict) and "metrics" in value:
                    found.append((where, value))
                walk(value, where)
        elif isinstance(node, list):
            for value in node:
                walk(value, where)

    for path in sorted((CONTRACT / "examples").glob("*/*.json")):
        example = json.loads(path.read_text())
        if example.get("body_valid", True):
            walk(example, f"{path.parent.name}/{path.stem}")
    return found


SPECS = contract_specs()


def test_found_specs():
    assert len(SPECS) > 20


@pytest.mark.parametrize("where, spec", SPECS, ids=[w for w, _ in SPECS])
def test_every_contract_spec_parses(where, spec):
    QuerySpec.model_validate(spec)


def test_deliberately_invalid_example_is_rejected():
    example = json.loads((CONTRACT / "examples" / "post_query" / "err_invalid_shape.json").read_text())
    with pytest.raises(Exception):
        QuerySpec.model_validate(example["request"]["body"]["spec"])


def _enum(*path):
    node = SCHEMA
    for key in path:
        node = node[key]
    for option in node.get("anyOf", [node]):
        if "enum" in option:
            return set(option["enum"])
    raise AssertionError(path)


def test_enumerations_match_the_contract():
    props = SCHEMA["properties"]
    assert set(QuerySpec.OPS) == _enum("properties", "filters", "items", "properties", "op")
    assert set(QuerySpec.GRAINS) == _enum("properties", "time", "properties", "grain")
    assert set(QuerySpec.TRANSFORMS) == _enum("properties", "transforms", "items", "properties", "type")
    assert props["limit"]["maximum"] == QuerySpec.MAX_LIMIT


def test_golden_specs_parse():
    cases = yaml.safe_load((ROOT / "tests" / "golden" / "nl_cases.yaml").read_text())["cases"]
    for case in cases:
        if case["spec"] is not None:  # intents without a query (list, open, delete, ...)
            QuerySpec.model_validate(case["spec"])
