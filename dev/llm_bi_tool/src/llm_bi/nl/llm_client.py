"""LLM clients. The LLM returns an Action as JSON constrained by a JSON schema (structured outputs).

`claude-sonnet-5-5` rejects forced tool_choice and non-default temperature, so the
schema goes in `output_config.format` instead of a forced tool call.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from typing import Protocol


log = logging.getLogger(__name__)


class LLMError(Exception):
    code = "llm_error"
    http_status = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message

    def to_dict(self) -> dict:
        return {"status": "error", "errors": [
            {"stage": "llm", "code": self.code, "message": self.message, "suggestions": [], "path": None}]}


class LLMUnavailable(LLMError):
    code = "llm_unavailable"
    http_status = 503

    def __init__(self, detail: str = ""):
        super().__init__("The language model is unavailable right now. Saved reports and buttons still work.")
        self.detail = detail


class LLMInvalidOutput(LLMError):
    code = "llm_invalid_output"
    http_status = 502

    def __init__(self, detail: str = ""):
        super().__init__("The language model returned something I couldn't use. Please rephrase and try again.")
        self.detail = detail


class LLMClient(Protocol):
    def complete(self, system: str, messages: list[dict], schema: dict) -> dict: ...


class FakeClient:
    """Scripted client for tests (and LLM_PROVIDER=fake): returns or raises the scripted items in order."""

    def __init__(self, script: list | None = None):
        self.script = list(script or [])
        self.calls: list[dict] = []

    def complete(self, system: str, messages: list[dict], schema: dict) -> dict:
        self.calls.append({"system": system, "messages": copy.deepcopy(messages), "schema": schema})
        if not self.script:
            raise LLMUnavailable("fake LLM has no scripted response")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return copy.deepcopy(item)


class AnthropicClient:
    """Claude via the official SDK, with structured JSON output."""

    def __init__(self, model: str, api_key: str | None = None, timeout_s: float = 30.0, max_retries: int = 1,
                 effort: str = "medium", client=None):
        self.model = model
        self.effort = effort
        self._client = client
        self._options = {"api_key": api_key, "timeout": timeout_s, "max_retries": max_retries}

    def _sdk(self):
        if self._client is None:
            import anthropic

            if not (self._options["api_key"] or os.environ.get("ANTHROPIC_API_KEY")):
                raise LLMUnavailable("No LLM API key is configured (set LLM_API_KEY).")

            self._client = anthropic.Anthropic(**self._options)
        return self._client

    def complete(self, system: str, messages: list[dict], schema: dict) -> dict:
        import anthropic

        try:
            response = self._sdk().messages.create(
                model=self.model,
                max_tokens=4096,
                system=system,
                messages=messages,
                output_config={"format": {"type": "json_schema", "schema": schema}, "effort": self.effort},
            )
        except anthropic.AnthropicError as exc:  # timeouts, connection, rate limits, 5xx, auth, bad config
            # Users see the generic message; the server log keeps the cause (e.g. a 400 on the schema).
            log.warning("LLM call failed: %s: %s", type(exc).__name__, exc)
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
        if response.stop_reason in ("refusal", "max_tokens"):
            raise LLMInvalidOutput(f"stop_reason={response.stop_reason}")
        text = next((b.text for b in response.content if b.type == "text"), None)
        try:
            out = json.loads(text) if text else None
        except json.JSONDecodeError as exc:
            raise LLMInvalidOutput(f"not JSON: {exc}") from exc
        if not isinstance(out, dict):
            raise LLMInvalidOutput("output is not a JSON object")
        return out


def make_client(provider: str, model: str, api_key: str | None) -> LLMClient:
    if provider == "fake":
        return FakeClient()
    return AnthropicClient(model=model, api_key=api_key)
