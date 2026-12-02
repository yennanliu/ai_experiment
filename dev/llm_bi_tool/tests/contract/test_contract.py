"""Stage C0 contract tests (doc/plan.md §3).

The contract is the agreement between the backend and frontend tracks:
JSON Schemas for every request/response, example exchanges for every
endpoint, and the shared list of error and warning codes. These tests keep
the contract internally consistent; the backend's API tests and the
frontend's mock API both build on it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contract"
SCHEMAS = CONTRACT / "schemas"
EXAMPLES = CONTRACT / "examples"
BASE_URI = "https://llm-bi.local/schemas/"

# Cases the frontend must be able to render (doc/plan.md §3 acceptance).
REQUIRED_EXAMPLES = [
    "post_query/ok_monthly_revenue_by_region",
    "post_query/ok_empty",
    "post_query/ok_with_warnings",
    "post_query/ok_truncated",
    "post_query/err_unknown_metric",
    "get_report/ok_model_changed",
    "get_report_data/ok_one_chart_failing",
    "put_report/err_version_conflict",
    "post_chat/create_chart_preview",
    "post_chat/clarify",
    "post_chat/unsupported",
    "post_chat/delete_needs_confirm",
]


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _schema_files() -> list[Path]:
    return sorted(SCHEMAS.glob("*.json"))


def _example_files() -> list[Path]:
    return sorted(EXAMPLES.glob("*/*.json"))


def _endpoints() -> list[dict]:
    return _load(CONTRACT / "endpoints.json")["endpoints"]


def _codes() -> list[dict]:
    return _load(CONTRACT / "error_codes.json")["codes"]


def _registry() -> Registry:
    resources = []
    for path in _schema_files():
        schema = _load(path)
        resources.append((BASE_URI + path.name, Resource.from_contents(schema)))
    return Registry().with_resources(resources)


def _validator(schema_name: str) -> Draft202012Validator:
    schema = _load(SCHEMAS / f"{schema_name}.json")
    return Draft202012Validator(schema, registry=_registry())


def _path_regex(template: str) -> re.Pattern:
    pattern = re.sub(r"\{[a-z_]+\}", r"[^/]+", template)
    return re.compile(f"^{pattern}$")


# --- structure -----------------------------------------------------------


def test_contract_layout_exists():
    for path in [
        CONTRACT / "endpoints.json",
        CONTRACT / "endpoints.md",
        CONTRACT / "error_codes.json",
        CONTRACT / "CHANGELOG.md",
    ]:
        assert path.is_file(), f"missing {path.relative_to(ROOT)}"
    assert _schema_files(), "no schemas"
    assert _example_files(), "no examples"


@pytest.mark.parametrize("path", _schema_files(), ids=lambda p: p.name)
def test_schema_is_valid_and_has_matching_id(path):
    schema = _load(path)
    Draft202012Validator.check_schema(schema)
    assert schema.get("$id") == BASE_URI + path.name


def test_every_ref_resolves():
    for path in _schema_files():
        text = path.read_text(encoding="utf-8")
        for ref in re.findall(r'"\$ref":\s*"([^"#]+)', text):
            assert (SCHEMAS / ref).is_file(), f"{path.name} refers to missing {ref}"


def test_endpoints_reference_existing_schemas():
    ids = [e["id"] for e in _endpoints()]
    assert len(ids) == len(set(ids)), "duplicate endpoint id"
    for endpoint in _endpoints():
        for key in ("request_schema", "response_schema"):
            name = endpoint.get(key)
            if name:
                assert (SCHEMAS / f"{name}.json").is_file(), f"{endpoint['id']}: {key} {name}"


def test_endpoints_md_documents_every_endpoint():
    text = (CONTRACT / "endpoints.md").read_text(encoding="utf-8")
    for endpoint in _endpoints():
        assert f"`{endpoint['method']} {endpoint['path']}`" in text, endpoint["id"]


def test_every_endpoint_has_success_and_error_examples():
    for endpoint in _endpoints():
        folder = EXAMPLES / endpoint["id"]
        examples = [_load(p) for p in sorted(folder.glob("*.json"))]
        assert any(200 <= e["status"] < 300 for e in examples), f"{endpoint['id']}: no success example"
        if endpoint.get("error_codes"):
            assert any(e["status"] >= 400 for e in examples), f"{endpoint['id']}: no error example"


def test_example_folders_match_endpoints():
    ids = {e["id"] for e in _endpoints()}
    folders = {p.name for p in EXAMPLES.iterdir() if p.is_dir()}
    assert folders == ids


@pytest.mark.parametrize("name", REQUIRED_EXAMPLES)
def test_required_example_exists(name):
    assert (EXAMPLES / f"{name}.json").is_file(), name


# --- examples ------------------------------------------------------------


@pytest.mark.parametrize(
    "path", _example_files(), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_example_matches_contract(path):
    example = _load(path)
    endpoint = {e["id"]: e for e in _endpoints()}[path.parent.name]
    request = example["request"]

    assert request["method"] == endpoint["method"]
    assert _path_regex(endpoint["path"]).match(request["path"]), request["path"]
    prefix = "ok" if example["status"] < 400 else "err"
    assert re.match(rf"^{prefix}(_|$)", path.stem) or (
        endpoint["id"] == "post_chat" and prefix == "ok"
    ), "name success examples ok / ok_*, errors err_*"

    if endpoint.get("request_schema"):
        validator = _validator(endpoint["request_schema"])
        if example.get("body_valid", True):
            validator.validate(request["body"])
        else:  # a deliberately malformed request, answered with a 4xx
            assert example["status"] >= 400 and not validator.is_valid(request["body"])
    else:
        assert "body" not in request

    status = example["status"]
    response = example["response"]
    if status >= 400:
        _validator("error").validate(response)
        known = {c["code"]: c for c in _codes() if c["kind"] == "error"}
        for err in response["errors"]:
            assert err["code"] in endpoint["error_codes"], f"{err['code']} not listed for endpoint"
            assert known[err["code"]]["http_status"] == status, err["code"]
    elif endpoint.get("content_type") == "text/csv":
        assert isinstance(response, str) and "\n" in response
    else:
        _validator(endpoint["response_schema"]).validate(response)


# --- codes ---------------------------------------------------------------


def test_error_codes_are_unique_and_complete():
    codes = _codes()
    names = [c["code"] for c in codes]
    assert len(names) == len(set(names)), "duplicate code"
    for code in codes:
        assert code["kind"] in {"error", "warning"}
        assert code["stage"] and code["message"]
        if code["kind"] == "error":
            assert 400 <= code["http_status"] < 600


def test_endpoint_error_codes_exist():
    known = {c["code"] for c in _codes() if c["kind"] == "error"}
    for endpoint in _endpoints():
        for code in endpoint.get("error_codes", []):
            assert code in known, f"{endpoint['id']}: unknown code {code}"


def test_warning_codes_in_examples_exist():
    known = {c["code"] for c in _codes() if c["kind"] == "warning"}
    for path in _example_files():
        for code in re.findall(r'"warning_code":\s*"([a-z_]+)"', path.read_text()):
            assert code in known, f"{path.name}: unknown warning {code}"
        for warning in _iter_warnings(_load(path)):
            assert warning["code"] in known, f"{path.name}: unknown warning {warning['code']}"


def _iter_warnings(node):
    if isinstance(node, dict):
        if isinstance(node.get("warnings"), list):
            yield from node["warnings"]
        for value in node.values():
            yield from _iter_warnings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_warnings(value)


def test_changelog_records_v1():
    assert "## v1" in (CONTRACT / "CHANGELOG.md").read_text(encoding="utf-8")
