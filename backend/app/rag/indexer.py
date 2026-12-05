"""P3 — Chroma collection with explicit embeddings and filterable metadata.

Chroma is never allowed to choose an embedding function: every add/query passes
vectors explicitly. This avoids its default ONNX MiniLM download and keeps the
384-d dimension aligned with the repo-local SentenceTransformer.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.config import settings
from app.errors import IndexingError
from app.logging import get_logger
from app.models.schemas import Chunk
from app.rag.embedder import EMBED_DIM, NORM_TOLERANCE

log = get_logger(__name__)

SCHEMA_VERSION = "1"
UPSERT_BATCH = 100
SELF_RETRIEVAL_MIN = 0.95


def _collection_metadata() -> dict[str, str]:
    return {"hnsw:space": "cosine", "schema_version": SCHEMA_VERSION}


def _chroma() -> tuple[Any, Any]:
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
    except Exception as exc:  # pragma: no cover - import failure is environmental
        raise IndexingError("chromadb is not installed; install requirements.txt") from exc
    return chromadb, ChromaSettings


@lru_cache(maxsize=4)
def _get_client(path: str) -> Any:
    chromadb, ChromaSettings = _chroma()
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(target),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_client(path: Path | str | None = None) -> Any:
    """Return a cached persistent client for ``path`` (default: settings)."""
    target = Path(path) if path is not None else settings.chroma_path
    return _get_client(str(target))


def clear_client_cache() -> None:
    """Drop cached clients; used by tests so temp directories can be released."""
    _get_client.cache_clear()


def get_collection(
    *,
    path: Path | str | None = None,
    name: str | None = None,
    create: bool = True,
) -> Any | None:
    client = get_client(path)
    collection_name = name or settings.collection
    if create:
        return client.get_or_create_collection(
            name=collection_name,
            metadata=_collection_metadata(),
            embedding_function=None,
        )
    try:
        return client.get_collection(name=collection_name, embedding_function=None)
    except Exception as exc:
        log.debug(
            "collection_missing",
            name=collection_name,
            error=type(exc).__name__,
        )
        return None


def delete_collection(
    *,
    path: Path | str | None = None,
    name: str | None = None,
) -> bool:
    client = get_client(path)
    collection_name = name or settings.collection
    try:
        client.delete_collection(collection_name)
        return True
    except Exception as exc:
        log.debug(
            "collection_delete_skipped",
            name=collection_name,
            error=type(exc).__name__,
        )
        return False


def collection_count(
    *,
    path: Path | str | None = None,
    name: str | None = None,
) -> int:
    collection = get_collection(path=path, name=name, create=False)
    return collection.count() if collection is not None else 0


def chunk_metadata(chunk: Chunk) -> dict[str, str | int]:
    """Chroma metadata: only primitives, and ``""`` instead of ``None``."""
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "fund_slug": chunk.fund_slug,
        "section": chunk.section.value,
        "section_title": chunk.section_title,
        "url": chunk.url,
        "fetched_at": chunk.fetched_at,
        "nav_date": chunk.nav_date or "",
        "source_domain": chunk.source_domain,
        "ordinal": chunk.ordinal,
    }


def _validated_vectors(chunks: Sequence[Chunk], embeddings: np.ndarray) -> np.ndarray:
    items = list(chunks)
    if not items:
        raise IndexingError("cannot index an empty chunk list")
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.shape != (len(items), EMBED_DIM):
        raise IndexingError(
            f"embeddings shape {vectors.shape} != ({len(items)}, {EMBED_DIM})"
        )
    if not np.isfinite(vectors).all():
        raise IndexingError("embeddings contain non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=NORM_TOLERANCE):
        raise IndexingError(
            f"embeddings are not normalized (min={norms.min():.6f}, max={norms.max():.6f})"
        )
    ids = [chunk.chunk_id for chunk in items]
    if len(set(ids)) != len(ids):
        raise IndexingError("duplicate chunk_id values cannot be indexed")
    if any(not chunk.text.strip() for chunk in items):
        raise IndexingError("every indexed chunk must have non-empty text")
    return vectors


def upsert_chunks(
    chunks: Sequence[Chunk],
    embeddings: np.ndarray,
    *,
    path: Path | str | None = None,
    name: str | None = None,
    rebuild: bool = False,
    batch_size: int = UPSERT_BATCH,
) -> Any:
    """Upsert chunks + vectors; fail if the collection count is not exact."""
    items = list(chunks)
    vectors = _validated_vectors(items, embeddings)
    collection_name = name or settings.collection

    if rebuild:
        delete_collection(path=path, name=collection_name)
    collection = get_collection(path=path, name=collection_name, create=True)
    before = collection.count()

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        collection.upsert(
            ids=[chunk.chunk_id for chunk in batch],
            embeddings=vectors[start : start + batch_size],
            documents=[chunk.text for chunk in batch],
            metadatas=[chunk_metadata(chunk) for chunk in batch],
        )

    after = collection.count()
    expected = len({chunk.chunk_id for chunk in items})
    if after != expected:
        raise IndexingError(
            f"collection {collection_name!r} has {after} vectors; expected {expected}. "
            "Use --rebuild to remove stale IDs."
        )
    log.info(
        "collection_upserted",
        collection=collection_name,
        chunks=expected,
        before=before,
        after=after,
        rebuilt=rebuild,
    )
    return collection


def self_retrieval_check(
    collection: Any,
    embeddings: np.ndarray,
    chunk_ids: Sequence[str],
    *,
    sample_size: int = 10,
) -> dict[str, Any]:
    """Query sampled chunks with their own vectors; require top-1 accuracy ≥95%."""
    ids = list(chunk_ids)
    vectors = np.asarray(embeddings, dtype=np.float32)
    if len(ids) != len(vectors):
        raise IndexingError(
            f"self-retrieval inputs differ: {len(ids)} ids vs {len(vectors)} vectors"
        )
    if not ids:
        raise IndexingError("cannot self-check an empty collection")

    if len(ids) <= sample_size:
        indices = list(range(len(ids)))
    else:
        indices = sorted(
            {int(round(value)) for value in np.linspace(0, len(ids) - 1, sample_size)}
        )

    hits = 0
    misses: list[dict[str, str | None]] = []
    top_scores: list[float] = []
    for index in indices:
        result = collection.query(
            query_embeddings=[vectors[index].tolist()],
            n_results=1,
            include=["metadatas", "distances"],
        )
        top_id = result["ids"][0][0] if result["ids"] and result["ids"][0] else None
        distance = (
            result["distances"][0][0]
            if result.get("distances") and result["distances"][0]
            else None
        )
        if distance is not None:
            top_scores.append(1.0 - float(distance))
        if top_id == ids[index]:
            hits += 1
        else:
            misses.append({"expected": ids[index], "actual": top_id})

    total = len(indices)
    accuracy = hits / total if total else 0.0
    report = {
        "accuracy": accuracy,
        "hits": hits,
        "total": total,
        "sample_size": sample_size,
        "misses": misses,
        "min_top_score": min(top_scores) if top_scores else None,
    }
    if accuracy < SELF_RETRIEVAL_MIN:
        raise IndexingError(
            f"self-retrieval accuracy {accuracy:.3f} < {SELF_RETRIEVAL_MIN:.2f} "
            f"({hits}/{total}); inspect chunking or the embedding model"
        )
    log.info("self_retrieval_passed", **report)
    return report


__all__ = [
    "SCHEMA_VERSION",
    "SELF_RETRIEVAL_MIN",
    "UPSERT_BATCH",
    "chunk_metadata",
    "clear_client_cache",
    "collection_count",
    "delete_collection",
    "get_client",
    "get_collection",
    "self_retrieval_check",
    "upsert_chunks",
]
