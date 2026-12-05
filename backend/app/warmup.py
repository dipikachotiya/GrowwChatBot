"""P7 — startup warm-up for the embedding model and the Chroma collection.

A cold MiniLM load costs tens of seconds on some disks. Doing it inside the
first chat request makes the demo look broken, so the lifespan hook pays that
cost before the server advertises readiness. Warm-up is deliberately
best-effort: a missing model or index is logged with an actionable message and
the API still starts (chat then returns its normal setup/not-covered response).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from starlette.concurrency import run_in_threadpool

from app.logging import get_logger
from app.rag import embedder, indexer

log = get_logger(__name__)

WARMUP_QUERY = "warm up the embedding model"


@dataclass(frozen=True)
class WarmupResult:
    ok: bool
    model_load_ms: float = 0.0
    query_ms: float = 0.0
    collection_ms: float = 0.0
    collection_count: int = 0
    total_ms: float = 0.0
    error: str | None = None


async def warm_up() -> WarmupResult:
    """Load the model, encode one query, and open the collection."""
    total_started = time.perf_counter()

    model_started = time.perf_counter()
    try:
        await run_in_threadpool(embedder.get_model)
    except Exception as exc:  # noqa: BLE001 - startup must not crash
        elapsed = round((time.perf_counter() - total_started) * 1000.0, 2)
        hint = (
            "model weights are not cached; run the index build once online "
            f"to populate {embedder.settings.model_cache_dir}"
            if not embedder.model_cached()
            else "model cache exists but loading failed"
        )
        log.warning(
            "warmup_failed",
            stage="model",
            error=type(exc).__name__,
            message=str(exc),
            hint=hint,
            total_ms=elapsed,
        )
        return WarmupResult(ok=False, total_ms=elapsed, error=str(exc))
    model_load_ms = round((time.perf_counter() - model_started) * 1000.0, 2)

    query_started = time.perf_counter()
    try:
        await run_in_threadpool(embedder.embed_query, WARMUP_QUERY)
    except Exception as exc:  # noqa: BLE001 - model loaded but query path broke
        elapsed = round((time.perf_counter() - total_started) * 1000.0, 2)
        log.warning(
            "warmup_failed",
            stage="query",
            error=type(exc).__name__,
            message=str(exc),
            model_load_ms=model_load_ms,
            total_ms=elapsed,
        )
        return WarmupResult(
            ok=False,
            model_load_ms=model_load_ms,
            total_ms=elapsed,
            error=str(exc),
        )
    query_ms = round((time.perf_counter() - query_started) * 1000.0, 2)

    collection_started = time.perf_counter()
    try:
        count = await run_in_threadpool(indexer.collection_count)
    except Exception as exc:  # noqa: BLE001 - empty/corrupt index is recoverable
        elapsed = round((time.perf_counter() - total_started) * 1000.0, 2)
        log.warning(
            "warmup_failed",
            stage="collection",
            error=type(exc).__name__,
            message=str(exc),
            model_load_ms=model_load_ms,
            query_ms=query_ms,
            total_ms=elapsed,
        )
        return WarmupResult(
            ok=False,
            model_load_ms=model_load_ms,
            query_ms=query_ms,
            total_ms=elapsed,
            error=str(exc),
        )
    collection_ms = round((time.perf_counter() - collection_started) * 1000.0, 2)

    total_ms = round((time.perf_counter() - total_started) * 1000.0, 2)
    log.info(
        "warmup_complete",
        model_load_ms=model_load_ms,
        query_ms=query_ms,
        collection_ms=collection_ms,
        collection_count=count,
        total_ms=total_ms,
    )
    if count == 0:
        log.warning(
            "warmup_empty_index",
            hint="run backend/scripts/build_index.py --stage all --rebuild",
        )
    return WarmupResult(
        ok=True,
        model_load_ms=model_load_ms,
        query_ms=query_ms,
        collection_ms=collection_ms,
        collection_count=count,
        total_ms=total_ms,
    )


__all__ = ["WarmupResult", "warm_up"]
