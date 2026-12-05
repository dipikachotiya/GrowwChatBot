"""P5d — cached, non-blocking Groq reachability probe for ``/api/health``.

The probe uses ``GET /models`` with a 2 s timeout and caches the result for 60 s.
It never raises: a missing key or network failure reports ``False``.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from app.config import settings
from app.logging import get_logger

log = get_logger(__name__)

_CACHE_TTL_S = 60.0
_cache: tuple[float, bool] | None = None


def reset_health_cache() -> None:
    """Test helper: forget the cached reachability result."""
    global _cache
    _cache = None


async def is_reachable(*, transport: httpx.AsyncBaseTransport | None = None) -> bool:
    """Return whether Groq answers a lightweight models request.

    Cached for ``settings.llm_health_cache_s`` seconds. Never blocks longer than
    ``settings.llm_health_timeout_s`` (default 2 s).
    """
    global _cache
    now = time.monotonic()
    if transport is None and _cache is not None and now - _cache[0] < _CACHE_TTL_S:
        return _cache[1]

    if not settings.groq_configured:
        _cache = (now, False)
        return False

    api_key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        async with httpx.AsyncClient(
            base_url=settings.groq_base_url.rstrip("/"),
            timeout=settings.llm_health_timeout_s,
            transport=transport,
        ) as client:
            response = await client.get("/models", headers=headers)
            reachable = response.status_code == 200
    except Exception as exc:  # health checks must never raise
        log.warning("llm_health_probe_failed", error=type(exc).__name__)
        reachable = False

    _cache = (now, reachable)
    return reachable


def cached_state() -> bool | None:
    """Return the cached value without probing (test/debug helper)."""
    return _cache[1] if _cache is not None else None


__all__ = ["cached_state", "is_reachable", "reset_health_cache"]
