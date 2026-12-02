"""Validate backend responses against contract/schemas (doc/plan.md §2, B6)."""

import json
from functools import cache
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMAS = Path(__file__).resolve().parents[1] / "contract" / "schemas"
BASE_URI = "https://llm-bi.local/schemas/"


@cache
def _registry() -> Registry:
    return Registry().with_resources(
        (BASE_URI + p.name, Resource.from_contents(json.loads(p.read_text())))
        for p in SCHEMAS.glob("*.json")
    )


def validate_against(schema_name: str, instance) -> None:
    schema = json.loads((SCHEMAS / f"{schema_name}.json").read_text())
    Draft202012Validator(schema, registry=_registry()).validate(instance)
