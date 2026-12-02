"""B7: AnthropicClient request shape and error mapping, with a stub SDK (no network)."""

from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from llm_bi.nl.llm_client import AnthropicClient, FakeClient, LLMInvalidOutput, LLMUnavailable, make_client


class StubMessages:
    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def client_returning(result):
    messages = StubMessages(result)
    return AnthropicClient("claude-sonnet-5-5", client=SimpleNamespace(messages=messages)), messages


def response(text, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])


SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


def test_structured_output_request():
    client, messages = client_returning(response('{"intent": "list"}'))
    out = client.complete("sys", [{"role": "user", "content": "q"}], SCHEMA)
    assert out == {"intent": "list"}
    kw = messages.kwargs
    assert kw["model"] == "claude-sonnet-5-5" and kw["system"] == "sys"
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert "tool_choice" not in kw and "temperature" not in kw   # both rejected by current models


def _request():
    return httpx.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize("error", [
    anthropic.APITimeoutError(request=_request()),
    anthropic.APIConnectionError(request=_request()),
    anthropic.RateLimitError("slow down", response=httpx.Response(429, request=_request()), body=None),
    anthropic.InternalServerError("boom", response=httpx.Response(500, request=_request()), body=None),
])
def test_sdk_errors_mean_unavailable(error):
    client, _ = client_returning(error)
    with pytest.raises(LLMUnavailable):
        client.complete("s", [], SCHEMA)


@pytest.mark.parametrize("result", [
    response("not json"),
    response("[1, 2]"),
    response('{"a": 1}', stop_reason="refusal"),
    response('{"a"', stop_reason="max_tokens"),
    SimpleNamespace(stop_reason="end_turn", content=[]),
])
def test_unusable_output(result):
    client, _ = client_returning(result)
    with pytest.raises(LLMInvalidOutput):
        client.complete("s", [], SCHEMA)


def test_sdk_client_is_built_lazily_from_options(monkeypatch):
    built = {}
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: built.update(kw) or SimpleNamespace(messages=StubMessages(response("{}"))))
    client = AnthropicClient("m", api_key="k", timeout_s=5, max_retries=1)
    assert built == {}                       # nothing happens at construction
    client.complete("s", [], SCHEMA)
    assert built == {"api_key": "k", "timeout": 5, "max_retries": 1}


def test_make_client():
    assert isinstance(make_client("fake", "m", None), FakeClient)
    assert isinstance(make_client("anthropic", "m", "k"), AnthropicClient)
    with pytest.raises(LLMUnavailable):
        FakeClient().complete("s", [], SCHEMA)


def test_missing_api_key_is_unavailable_not_a_crash(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMUnavailable):  # → 503 llm_unavailable, not a 500
        AnthropicClient(model="claude-sonnet-5-5", api_key=None).complete("s", [{"role": "user", "content": "x"}], {})
