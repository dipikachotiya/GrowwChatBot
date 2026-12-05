"""P5b — Groq generation with JSON parsing, retry, and model fallback.

The client is deliberately small and injectable. Tests pass an object with an
async ``chat(messages, model, response_format=True)`` method or a real
``GroqClient`` with an ``httpx.MockTransport``. Logs never contain prompts,
questions, or answer text.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import httpx

from app.config import settings
from app.errors import GenerationError
from app.logging import get_logger
from app.models.schemas import RetrievedChunk
from app.rag.prompt import build_messages

log = get_logger(__name__)

DEFAULT_RETRY_DELAY_S = 0.5
MAX_CONFIDENCE = 1.0


class ChatClient(Protocol):
    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        response_format: bool = True,
    ) -> dict[str, Any]: ...


@dataclass
class GenerationResult:
    answer: str
    answered: bool
    used_chunk_ids: list[str]
    confidence: float
    model_used: str
    parse_mode: str
    latency_ms: float
    raw_usage: dict[str, Any] = field(default_factory=dict)


# P7: one keep-alive AsyncClient per event loop instead of a fresh TLS
# handshake on every answer. Tests that inject a transport keep the old
# per-call client, so their MockTransport isolation is unchanged.
_SHARED_CLIENT: httpx.AsyncClient | None = None
_SHARED_CLIENT_KEY: tuple[str, float, str] | None = None
_SHARED_CLIENT_LOOP: asyncio.AbstractEventLoop | None = None


def _shared_client(*, base_url: str, timeout_s: float, api_key: str) -> httpx.AsyncClient:
    global _SHARED_CLIENT, _SHARED_CLIENT_KEY, _SHARED_CLIENT_LOOP

    loop = asyncio.get_running_loop()
    key = (base_url, float(timeout_s), api_key)
    if (
        _SHARED_CLIENT is None
        or _SHARED_CLIENT.is_closed
        or _SHARED_CLIENT_LOOP is not loop
        or _SHARED_CLIENT_KEY != key
    ):
        _SHARED_CLIENT = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
        _SHARED_CLIENT_LOOP = loop
        _SHARED_CLIENT_KEY = key
    return _SHARED_CLIENT


async def aclose_shared_client() -> None:
    """Close the keep-alive client during app shutdown."""
    global _SHARED_CLIENT, _SHARED_CLIENT_KEY, _SHARED_CLIENT_LOOP

    client, _SHARED_CLIENT = _SHARED_CLIENT, None
    _SHARED_CLIENT_KEY = None
    _SHARED_CLIENT_LOOP = None
    if client is not None and not client.is_closed:
        await client.aclose()



class GroqClient:
    """Minimal async Groq chat-completions client."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if api_key is None and settings.groq_api_key is not None:
            api_key = settings.groq_api_key.get_secret_value()
        self.api_key = api_key
        self.base_url = (base_url or settings.groq_base_url).rstrip("/")
        self.timeout_s = timeout_s if timeout_s is not None else settings.llm_timeout_s
        self.transport = transport

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        response_format: bool = True,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise GenerationError("GROQ_API_KEY is not configured")
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 350,
        }
        if response_format:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Authorization": f"Bearer {self.api_key}"}
        if self.transport is not None:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_s,
                transport=self.transport,
            ) as client:
                response = await client.post(
                    "/chat/completions", json=payload, headers=headers
                )
                response.raise_for_status()
                return response.json()

        client = _shared_client(
            base_url=self.base_url,
            timeout_s=self.timeout_s,
            api_key=self.api_key,
        )
        response = await client.post("/chat/completions", json=payload, headers=headers)
        response.raise_for_status()
        return response.json()


def _extract_json_object(text: str) -> str | None:
    """Return the first balanced JSON object, respecting strings and escapes."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", ""}
    return bool(value)


def _coerce_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.5
    return min(MAX_CONFIDENCE, max(0.0, confidence))


def _coerce_ids(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if isinstance(item, (str, int))]
    return []


def _coerce_payload(
    payload: dict[str, Any],
    *,
    context_ids: set[str],
    top_chunk_id: str | None,
) -> tuple[bool, str, list[str], float]:
    answered = _coerce_bool(payload.get("answered", True))
    answer = payload.get("answer")
    answer = answer.strip() if isinstance(answer, str) else ("" if answer is None else str(answer).strip())

    used: list[str] = []
    for chunk_id in _coerce_ids(payload.get("used_chunk_ids")):
        if chunk_id in context_ids and chunk_id not in used:
            used.append(chunk_id)

    if answered and not used and top_chunk_id:
        used = [top_chunk_id]
    if not answer:
        answered = False
        used = []
    if not answered:
        used = []

    return answered, answer, used, _coerce_confidence(payload.get("confidence", 0.5))


def parse_content(
    content: str,
    *,
    context_ids: set[str],
    top_chunk_id: str | None,
) -> tuple[bool, str, list[str], float, str]:
    """Parse JSON → first balanced JSON object → plain text."""
    if not isinstance(content, str) or not content.strip():
        raise GenerationError("model returned empty content")
    text = content.strip()

    payload: dict[str, Any] | None = None
    parse_mode = "json"
    try:
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            payload = loaded
    except json.JSONDecodeError:
        payload = None

    if payload is None:
        candidate = _extract_json_object(text)
        if candidate is not None:
            try:
                loaded = json.loads(candidate)
                if isinstance(loaded, dict):
                    payload = loaded
                    parse_mode = "regex"
            except json.JSONDecodeError:
                payload = None

    if payload is None:
        answer = text.strip()
        used = [top_chunk_id] if top_chunk_id else []
        return True, answer, used, 0.5, "plain"

    answered, answer, used, confidence = _coerce_payload(
        payload,
        context_ids=context_ids,
        top_chunk_id=top_chunk_id,
    )
    return answered, answer, used, confidence, parse_mode


def _status_code(exc: Exception) -> int | None:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    return None


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    status = _status_code(exc)
    return status == 429 or (status is not None and 500 <= status < 600)


async def _attempt(
    client: ChatClient,
    messages: list[dict[str, str]],
    model: str,
    *,
    attempts: int,
    retry_delay_s: float,
) -> dict[str, Any]:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return await client.chat(messages, model, response_format=True)
        except Exception as exc:  # classified below
            last = exc
            if not _retryable(exc) or attempt + 1 >= attempts:
                raise
            log.warning(
                "generation_retry",
                model=model,
                attempt=attempt + 1,
                status=_status_code(exc),
                error=type(exc).__name__,
            )
            if retry_delay_s > 0:
                await asyncio.sleep(retry_delay_s)
    raise last or GenerationError("generation failed")


async def generate(
    question: str,
    chunks: Sequence[RetrievedChunk],
    *,
    client: ChatClient | None = None,
    models: Sequence[str] | None = None,
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
    max_context_tokens: int | None = None,
    feedback: str | None = None,
) -> GenerationResult:
    """Generate one answer, retrying once and then trying the fallback model."""
    if not chunks:
        raise GenerationError("cannot generate without context chunks")

    ordered = sorted(chunks, key=lambda chunk: (-chunk.score, chunk.chunk_id))
    context_ids = {chunk.chunk_id for chunk in ordered}
    top_chunk_id = ordered[0].chunk_id
    prompt = build_messages(
        question,
        ordered,
        max_context_tokens=max_context_tokens or 800,
        feedback=feedback,
    )

    model_list: list[str] = []
    for model in models or (settings.groq_model, settings.groq_fallback_model):
        if model and model not in model_list:
            model_list.append(model)
    if not model_list:
        raise GenerationError("no Groq model configured")

    active_client = client or GroqClient()
    started = time.perf_counter()
    payload: dict[str, Any] | None = None
    model_used = model_list[0]

    try:
        payload = await _attempt(
            active_client,
            prompt.messages,
            model_list[0],
            attempts=2,
            retry_delay_s=retry_delay_s,
        )
        model_used = model_list[0]
    except Exception as exc:
        if not _retryable(exc):
            raise GenerationError("generation request failed") from exc
        log.warning(
            "generation_primary_failed",
            model=model_list[0],
            status=_status_code(exc),
            error=type(exc).__name__,
        )
        if len(model_list) < 2:
            raise GenerationError("generation failed after retry") from exc
        try:
            payload = await _attempt(
                active_client,
                prompt.messages,
                model_list[1],
                attempts=1,
                retry_delay_s=retry_delay_s,
            )
            model_used = model_list[1]
        except Exception as fallback_exc:
            raise GenerationError("generation failed after fallback") from fallback_exc

    if payload is None:
        raise GenerationError("generation returned no payload")

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise GenerationError("generation response shape is invalid") from exc

    answered, answer, used, confidence, parse_mode = parse_content(
        content,
        context_ids=context_ids,
        top_chunk_id=top_chunk_id,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    usage = payload.get("usage") or {}
    result = GenerationResult(
        answer=answer,
        answered=answered,
        used_chunk_ids=used,
        confidence=confidence,
        model_used=model_used,
        parse_mode=parse_mode,
        latency_ms=elapsed_ms,
        raw_usage=usage if isinstance(usage, dict) else {},
    )
    log.info(
        "generation_completed",
        model=model_used,
        parse_mode=parse_mode,
        latency_ms=round(elapsed_ms, 2),
        answered=answered,
        used_chunks=len(used),
        confidence=confidence,
        prompt_tokens=usage.get("prompt_tokens") if isinstance(usage, dict) else None,
        completion_tokens=usage.get("completion_tokens") if isinstance(usage, dict) else None,
    )
    return result


__all__ = [
    "ChatClient",
    "GenerationResult",
    "GroqClient",
    "generate",
    "parse_content",
]
