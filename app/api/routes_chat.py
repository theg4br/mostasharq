"""Streaming SSE chat router for POST /api/v1/chat."""

from __future__ import annotations

import json
from typing import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.core.schemas import ChatRequest
from app.orchestrator.chat_pipeline import ChatPipeline

router = APIRouter(prefix="/api/v1", tags=["chat"])


def _format_sse(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/chat")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    """Stream legal citations immediately followed by grounded 3B analysis tokens via SSE."""
    pipeline: ChatPipeline = request.app.state.chat_pipeline

    async def event_generator() -> AsyncIterator[str]:
        async for event_name, payload in pipeline.stream_response(body):
            yield _format_sse(event_name, payload)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
