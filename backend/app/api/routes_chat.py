"""P5d — chat endpoints: buffered JSON and validated SSE streaming.

Both routes call the single pipeline. SSE never emits a token until generation
and validation have completed, so the client can trust every character it sees.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.errors import GenerationError, IndexingError, RetrievalError
from app.logging import get_logger
from app.models.schemas import ChatRequest, ChatResponse
from app.rag import pipeline

log = get_logger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])

SSE_STAGES = ("pii", "intent", "retrieval", "generation", "validation")
_TOKEN_RE = re.compile(r"\S+\s*")
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def new_request_id() -> str:
    return "req_" + uuid.uuid4().hex[:16]


def error_payload(
    *,
    code: str,
    message: str,
    retryable: bool,
    request_id: str | None = None,
) -> dict:
    """Stable, leak-free error envelope shared by JSON routes and handlers."""
    return {
        "error": {"code": code, "message": message, "retryable": retryable},
        "request_id": request_id or new_request_id(),
    }


def _service_unavailable(message: str, *, code: str = "service_unavailable") -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content=error_payload(code=code, message=message, retryable=True),
    )


def sse_event(event: str, payload: dict) -> str:
    """Render one SSE frame with UTF-8 JSON and a blank-line terminator."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def token_chunks(answer: str) -> list[str]:
    """Split into word-sized pieces whose concatenation is exactly ``answer``."""
    if not answer:
        return []
    pieces = _TOKEN_RE.findall(answer)
    if pieces and "".join(pieces) != answer:
        # Fallback that preserves unusual whitespace such as leading spaces.
        return [answer[index : index + 10] for index in range(0, len(answer), 10)]
    return pieces


async def _run_pipeline(payload: ChatRequest) -> ChatResponse:
    return await asyncio.wait_for(
        pipeline.process(payload),
        timeout=settings.request_timeout_s,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse | JSONResponse:
    """Full JSON answer, including citation and stage timings."""
    try:
        return await _run_pipeline(payload)
    except (asyncio.TimeoutError, TimeoutError):
        log.warning("chat_timeout", stage="pipeline")
        return _service_unavailable(
            "The request took too long. Please try again.",
            code="timeout",
        )
    except (GenerationError, RetrievalError, IndexingError):
        log.warning("chat_dependency_unavailable", stage="pipeline")
        return _service_unavailable(
            "The answer service is temporarily unavailable. Please try again."
        )


async def _stream_events(payload: ChatRequest, request: Request):
    try:
        response = await _run_pipeline(payload)
    except (asyncio.TimeoutError, TimeoutError):
        log.warning("chat_stream_timeout")
        yield sse_event(
            "error",
            {"message": "The request took too long. Please try again.", "retryable": True},
        )
        return
    except Exception as exc:  # noqa: BLE001 - stream must end cleanly
        log.exception("chat_stream_failed", error=type(exc).__name__)
        yield sse_event(
            "error",
            {"message": "Something went wrong. Please try again.", "retryable": True},
        )
        return

    for stage in SSE_STAGES:
        yield sse_event(
            "stage",
            {"stage": stage, "ms": response.stages.get(f"{stage}_ms", 0.0)},
        )
    if await request.is_disconnected():
        return

    for piece in token_chunks(response.answer):
        yield sse_event("token", {"text": piece})
        if settings.stream_delay_s > 0:
            await asyncio.sleep(settings.stream_delay_s)
        if await request.is_disconnected():
            return

    if response.citation is not None:
        yield sse_event("citation", response.citation.model_dump(mode="json"))
    yield sse_event("done", response.model_dump(mode="json"))


@router.post("/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    """SSE: ``stage``* → ``token``* → ``citation`` → ``done`` (or ``error``)."""
    return StreamingResponse(
        _stream_events(payload, request),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


__all__ = [
    "SSE_HEADERS",
    "SSE_STAGES",
    "chat",
    "chat_stream",
    "error_payload",
    "new_request_id",
    "router",
    "sse_event",
    "token_chunks",
]
