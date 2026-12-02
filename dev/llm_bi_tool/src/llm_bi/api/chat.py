"""POST /api/chat (tech design §5): never saves anything."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import Field

from llm_bi.api.models import _Strict
from llm_bi.api.services import Services, services_dep

router = APIRouter(prefix="/api")


class ChatContext(_Strict):
    report_id: int | None = Field(default=None, ge=1)
    version: int | None = Field(default=None, ge=1)
    chart_id: str | None = Field(default=None, pattern=r"^c_[a-z0-9]{4,}$")


class Turn(_Strict):
    role: Literal["user", "assistant"]
    text: str


class ChatRequest(_Strict):
    text: str = Field(min_length=1, max_length=2000)
    context: ChatContext = ChatContext()
    history: list[Turn] = Field(default=[], max_length=20)


@router.post("/chat", summary="Natural-language request → preview / answer / clarification / confirmation")
def chat(body: ChatRequest, s: Services = Depends(services_dep)) -> dict:
    return s.orchestrator.handle(body.text, body.context.model_dump(), [t.model_dump() for t in body.history])
