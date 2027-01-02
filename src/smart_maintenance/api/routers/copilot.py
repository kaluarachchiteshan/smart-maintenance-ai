"""Maintenance copilot grounded in fleet data and manuals."""

from __future__ import annotations

from fastapi import APIRouter

from smart_maintenance.api.deps import PlatformDep
from smart_maintenance.api.schemas import CopilotRequest, CopilotResponse

router = APIRouter(prefix="/api/v1", tags=["copilot"])


@router.post("/copilot/ask", response_model=CopilotResponse, summary="Ask the copilot")
def ask(body: CopilotRequest, platform: PlatformDep) -> dict:
    """Answer a maintenance question with cited manual sections and referenced engines."""
    history = [message.model_dump() for message in body.history]
    answer = platform.copilot().ask(body.question, history=history)
    return {
        "answer": answer.text,
        "sources": answer.sources,
        "assets": answer.assets,
        "intent": answer.intent,
    }
