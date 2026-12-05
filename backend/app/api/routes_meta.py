"""Meta routes: health, corpus inventory, and the guarded reindex hook."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.config import get_corpus, settings
from app.errors import IndexingError
from app.logging import get_logger
from app.models.schemas import Chunk, CorpusDoc, HealthResponse
from app.rag import answer as answer_module
from app.rag import embedder, indexer, llm_health

log = get_logger(__name__)

router = APIRouter(prefix="/api", tags=["meta"])

LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost"}


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + component status; the LLM probe is cached and time-boxed."""
    corpus = get_corpus()
    return HealthResponse(
        status="ok",
        model_loaded=embedder.is_loaded(),
        collection_count=indexer.collection_count(),
        llm_reachable=await llm_health.is_reachable(),
        corpus_docs=len(corpus.documents),
        version=settings.app_version,
    )


@router.get("/corpus", response_model=list[CorpusDoc])
async def corpus_inventory() -> list[CorpusDoc]:
    """The five allowlisted documents with real artifact dates and chunk counts."""
    pages = answer_module.pages_index()
    chunks = answer_module.load_chunks()
    if not pages or not chunks:
        raise HTTPException(
            status_code=503,
            detail=(
                "Corpus artifacts are missing. Run: "
                "python backend/scripts/build_index.py --stage all"
            ),
        )

    counts: dict[str, int] = {}
    for record in chunks.values():
        doc_id = record.get("doc_id")
        if isinstance(doc_id, str):
            counts[doc_id] = counts.get(doc_id, 0) + 1

    documents: list[CorpusDoc] = []
    for doc in get_corpus().documents:
        page = pages.get(doc.doc_id)
        documents.append(
            CorpusDoc(
                doc_id=doc.doc_id,
                url=doc.url,
                title=page.title if page is not None else doc.display_name,
                fund_slug=doc.fund_slug,
                role=doc.role,
                fetched_at=page.fetched_at if page is not None else None,
                nav_date=page.nav_date if page is not None else None,
                chunk_count=counts.get(doc.doc_id, 0),
            )
        )
    return documents


def _read_chunks() -> list[Chunk]:
    path = settings.processed_dir / "chunks.jsonl"
    if not path.exists():
        raise IndexingError(f"{path} not found; run build_index.py --stage all")
    records: list[Chunk] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(Chunk.model_validate_json(line))
        except Exception as exc:
            raise IndexingError(f"{path}:{line_no}: invalid chunk record") from exc
    return records


def _reindex_sync() -> dict[str, Any]:
    """Rebuild Chroma from the existing chunk/embedding artifacts."""
    chunks = _read_chunks()
    embeddings_path = settings.processed_dir / "embeddings.npy"
    ids_path = settings.processed_dir / "embedding_ids.json"
    if not embeddings_path.exists() or not ids_path.exists():
        raise IndexingError(
            "Embedding artifacts are missing; run build_index.py --stage all"
        )

    vectors = np.asarray(np.load(embeddings_path), dtype=np.float32)
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    expected = [chunk.chunk_id for chunk in chunks]
    if not isinstance(ids, list) or ids != expected:
        raise IndexingError(
            "embedding_ids.json does not match chunks.jsonl; re-run the embed stage"
        )
    if vectors.shape != (len(chunks), embedder.EMBED_DIM):
        raise IndexingError(
            f"embeddings shape {vectors.shape} != ({len(chunks)}, {embedder.EMBED_DIM})"
        )

    collection = indexer.upsert_chunks(chunks, vectors, rebuild=True)
    return {
        "status": "ok",
        "chunks": len(chunks),
        "collection_count": collection.count(),
    }


@router.post("/admin/reindex", status_code=202)
async def admin_reindex(request: Request) -> dict[str, Any]:
    """Dev-only hook; 404 when disabled or called from a non-local client."""
    client = request.client.host if request.client else None
    if not settings.enable_admin or client not in LOCAL_CLIENTS:
        raise HTTPException(status_code=404, detail="Not found")

    try:
        result = await run_in_threadpool(_reindex_sync)
    except IndexingError as exc:
        log.warning("admin_reindex_failed", error=type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Index artifacts are incomplete; run build_index.py first.",
        ) from exc
    log.info("admin_reindex_completed", **result)
    return result


__all__ = ["router"]
