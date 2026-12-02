"""Contract tests (plan.md §3, stage C0).

Every example in contract/examples/ must validate against its schema, and every
endpoint in contract/endpoints.json must have at least one success and one error
example. Both tracks rely on this: the backend asserts its responses match the
schemas, and the frontend mocks the API from these examples.
"""
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

CONTRACT = Path(__file__).resolve().parents[2] / "contract"
SCHEMAS = CONTRACT / "schemas"
EXAMPLES = CONTRACT / "examples"


def load(path: Path):
    return json.loads(path.read_text())


def _registry() -> Registry:
    resources = []
    for f in sorted(SCHEMAS.glob("*.json")):
        schema = load(f)
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


REGISTRY = _registry() if SCHEMAS.exists() else Registry()
ENDPOINTS = load(CONTRACT / "endpoints.json") if (CONTRACT / "endpoints.json").exists() else {}
ERROR_CODES = load(CONTRACT / "error_codes.json") if (CONTRACT / "error_codes.json").exists() else {}


def validator(schema_file: str) -> Draft202012Validator:
    schema = load(SCHEMAS / schema_file)
    return Draft202012Validator(schema, registry=REGISTRY, format_checker=FormatChecker())


def all_examples():
    return sorted(EXAMPLES.glob("*/*.json"))


def test_contract_folders_exist():
    assert (CONTRACT / "endpoints.md").is_file()
    assert ENDPOINTS, "contract/endpoints.json is missing or empty"
    assert ERROR_CODES.get("errors"), "contract/error_codes.json has no errors"
    assert all_examples(), "contract/examples/ is empty"


@pytest.mark.parametrize("schema_file", sorted(p.name for p in SCHEMAS.glob("*.json")))
def test_schemas_are_valid_json_schema(schema_file):
    Draft202012Validator.check_schema(load(SCHEMAS / schema_file))


@pytest.mark.parametrize("path", all_examples(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_example_matches_schema(path):
    endpoint = ENDPOINTS.get(path.parent.name)
    assert endpoint, f"examples folder {path.parent.name} is not an endpoint in endpoints.json"
    ex = load(path)
    req, resp = ex["request"], ex["response"]

    assert req["method"] == endpoint["method"]
    pattern = endpoint["path"].split("/")
    actual = req["path"].split("/")
    assert len(pattern) == len(actual) and all(
        p.startswith("{") or p == a for p, a in zip(pattern, actual)
    ), f"{req['path']} does not match {endpoint['path']}"

    if endpoint["request"]:
        validator(endpoint["request"]).validate(req["body"])
    else:
        assert req["body"] is None

    if resp["status"] < 400:
        if endpoint["response"]:
            assert resp["content_type"] == "application/json"
            validator(endpoint["response"]).validate(resp["body"])
        else:
            assert resp["content_type"] == "text/csv"
            assert isinstance(resp["body"], str) and resp["body"].endswith("\n")
    else:
        validator("error.json").validate(resp["body"])
        code = resp["body"]["code"]
        assert code in ERROR_CODES["errors"], f"unknown error code {code}"
        spec = ERROR_CODES["errors"][code]
        assert resp["status"] == spec["http_status"], f"{code} should be HTTP {spec['http_status']}"
        assert resp["body"]["stage"] == spec["stage"]
        assert code in endpoint["errors"], f"{code} is not listed for {path.parent.name}"


@pytest.mark.parametrize("name", sorted(ENDPOINTS))
def test_every_endpoint_has_success_and_error_example(name):
    statuses = [load(p)["response"]["status"] for p in (EXAMPLES / name).glob("*.json")]
    assert any(s < 400 for s in statuses), f"{name}: no success example"
    assert any(s >= 400 for s in statuses), f"{name}: no error example"


def test_endpoints_md_lists_every_endpoint():
    text = (CONTRACT / "endpoints.md").read_text()
    for name, ep in ENDPOINTS.items():
        assert f"`{name}`" in text and f"`{ep['path']}`" in text


def test_endpoint_error_codes_are_known():
    for name, ep in ENDPOINTS.items():
        for code in ep["errors"]:
            assert code in ERROR_CODES["errors"], f"{name} lists unknown code {code}"


def test_warning_codes_in_examples_are_known():
    def walk(o):
        if isinstance(o, dict):
            if "warnings" in o and isinstance(o["warnings"], list):
                for w in o["warnings"]:
                    yield w["code"]
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)

    for p in all_examples():
        for code in walk(load(p)):
            assert code in ERROR_CODES["warnings"], f"{p.name}: unknown warning {code}"


# The UI's awkward cases (plan.md §3 acceptance).
AWKWARD = [
    ("post_query", lambda b: b.get("row_count") == 0, "empty result"),
    ("post_query", lambda b: any(w["code"] != "truncated" for w in b.get("warnings", [])), "warnings"),
    ("post_query", lambda b: b.get("truncated") is True, "truncated result"),
    ("get_reports_id_data", lambda b: any("error" in c for c in b.get("charts", [])), "one failing chart"),
    ("put_reports_id", lambda b: b.get("code") == "version_conflict", "version conflict 409"),
    ("post_chat", lambda b: "clarification" in b, "clarify with options"),
    ("post_chat", lambda b: b.get("action", {}).get("intent") == "unsupported" and b.get("suggestions"),
     "unsupported with suggestions"),
    ("get_reports_id", lambda b: b.get("version", {}).get("model_changed") is True, "model-changed note"),
]


@pytest.mark.parametrize("endpoint, pred, label", AWKWARD, ids=[a[2] for a in AWKWARD])
def test_examples_cover_awkward_case(endpoint, pred, label):
    bodies = [load(p)["response"]["body"] for p in (EXAMPLES / endpoint).glob("*.json")]
    assert any(isinstance(b, dict) and pred(b) for b in bodies), f"no example for: {label}"


def test_conflict_example_carries_current_version():
    body = load(EXAMPLES / "put_reports_id" / "err_conflict.json")["response"]["body"]
    assert body["details"]["current_version"] > body["details"]["base_version"]
