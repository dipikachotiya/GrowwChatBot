"""Build the RAG artifacts, one stage at a time.

P1 writes ``pages.jsonl``; P2 writes ``chunks.jsonl`` + ``chunks_report.json``;
P3 writes ``embeddings.npy`` + ``embedding_ids.json`` and loads Chroma. No stage
silently re-runs an earlier one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from pydantic import BaseModel

import _bootstrap  # noqa: F401  (adds backend/ to sys.path)

from app.config import get_corpus, settings
from app.errors import ChunkingError, GrowwChatbotError, IndexingError
from app.logging import configure_logging, get_logger
from app.models.schemas import Chunk, PageRecord
from app.rag import indexer
from app.rag.chunker import build_report, chunk_pages, validate_chunk_count
from app.rag.cleaner import clean_pages
from app.rag.embedder import EMBED_DIM, embed_texts
from app.rag.loader import load_all

log = get_logger(__name__)

STAGES = ("pages", "chunks", "embed", "index", "all")
EMBEDDINGS_NAME = "embeddings.npy"
EMBEDDING_IDS_NAME = "embedding_ids.json"


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
                + "\n"
            )
    tmp.replace(path)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp.replace(path)


def write_npy(path: Path, vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    with tmp.open("wb") as handle:
        np.save(handle, vectors)
    tmp.replace(path)


def drop_derived(stage: str) -> None:
    """Invalidate the target artifact and anything built from it."""
    pages = settings.processed_dir / "pages.jsonl"
    chunks = settings.processed_dir / "chunks.jsonl"
    report = settings.processed_dir / "chunks_report.json"
    embeddings = settings.processed_dir / EMBEDDINGS_NAME
    ids = settings.processed_dir / EMBEDDING_IDS_NAME
    targets = {
        "pages": [pages, chunks, report, embeddings, ids],
        "chunks": [chunks, report, embeddings, ids],
        "embed": [embeddings, ids],
        "all": [pages, chunks, report, embeddings, ids],
    }.get(stage, [])
    for path in targets:
        if path.exists():
            path.unlink()
            log.info("artifact_dropped", path=str(path))


def build_pages(refresh: bool) -> list[PageRecord]:
    corpus = get_corpus()
    raws = load_all(corpus.documents, refresh=refresh)
    by_id = {doc.doc_id: doc for doc in corpus.documents}
    records = clean_pages((raw, by_id[raw.doc_id]) for raw in raws)

    path = settings.processed_dir / "pages.jsonl"
    write_jsonl(path, records)

    print(f"\npages.jsonl -> {path}")
    print(f"{'doc_id':<16}{'sections':>9}{'chars':>9}  nav_date")
    for record in records:
        chars = sum(len(section.text) for section in record.sections)
        print(f"{record.doc_id:<16}{len(record.sections):>9}{chars:>9}  {record.nav_date or '-'}")
    print(
        f"{'total':<16}{sum(len(r.sections) for r in records):>9}"
        f"{sum(len(s.text) for r in records for s in r.sections):>9}"
    )
    return records


def read_pages() -> list[PageRecord]:
    path = settings.processed_dir / "pages.jsonl"
    if not path.exists():
        raise ChunkingError(f"{path} not found; run --stage pages first")
    records: list[PageRecord] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(PageRecord.model_validate_json(line))
        except Exception as exc:
            raise ChunkingError(f"{path}:{line_no}: invalid PageRecord: {exc}") from exc
    if len(records) != 5:
        raise ChunkingError(f"{path}: expected 5 records, found {len(records)}")
    return records


def build_chunks() -> list[Chunk]:
    pages = read_pages()
    batch = chunk_pages(pages)
    validate_chunk_count(batch)

    chunks_path = settings.processed_dir / "chunks.jsonl"
    report_path = settings.processed_dir / "chunks_report.json"
    write_jsonl(chunks_path, batch.chunks)
    report = build_report(batch)
    write_json(report_path, report)

    per_doc: dict[str, int] = report["per_doc"]  # type: ignore[assignment]
    print(f"\nchunks.jsonl -> {chunks_path}")
    print(f"chunks_report.json -> {report_path}")
    print(f"{'doc_id':<16}{'chunks':>8}")
    for doc_id in sorted(per_doc):
        print(f"{doc_id:<16}{per_doc[doc_id]:>8}")
    print(f"{'total':<16}{report['total_chunks']:>8}")
    print(
        f"tokens min={report['min_token_estimate']} "
        f"max={report['max_token_estimate']} "
        f"duplicates_removed={report['duplicates_removed']} "
        f"tokenizer={report['tokenizer']}"
    )
    for warning in report["warnings"]:  # type: ignore[union-attr]
        print(f"warning: {warning}")
    return batch.chunks


def read_chunks() -> list[Chunk]:
    path = settings.processed_dir / "chunks.jsonl"
    if not path.exists():
        raise ChunkingError(f"{path} not found; run --stage chunks first")
    chunks: list[Chunk] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            chunks.append(Chunk.model_validate_json(line))
        except Exception as exc:
            raise ChunkingError(f"{path}:{line_no}: invalid Chunk: {exc}") from exc
    if not 40 <= len(chunks) <= 150:
        raise ChunkingError(
            f"{path}: chunk count {len(chunks)} outside hard range 40-150"
        )
    ids = [chunk.chunk_id for chunk in chunks]
    if len(set(ids)) != len(ids):
        raise ChunkingError(f"{path}: duplicate chunk_id values")
    return chunks


def build_embeddings() -> tuple[list[Chunk], np.ndarray]:
    chunks = read_chunks()
    vectors = embed_texts([chunk.embed_text for chunk in chunks])
    if vectors.shape != (len(chunks), EMBED_DIM):
        raise IndexingError(
            f"embeddings shape {vectors.shape} != ({len(chunks)}, {EMBED_DIM})"
        )

    embeddings_path = settings.processed_dir / EMBEDDINGS_NAME
    ids_path = settings.processed_dir / EMBEDDING_IDS_NAME
    write_npy(embeddings_path, vectors)
    write_json(ids_path, [chunk.chunk_id for chunk in chunks])

    norms = np.linalg.norm(vectors, axis=1)
    print(f"\nembeddings.npy -> {embeddings_path}")
    print(f"embedding_ids.json -> {ids_path}")
    print(
        f"vectors {vectors.shape[0]} x {vectors.shape[1]} "
        f"dtype={vectors.dtype} norms min={norms.min():.6f} max={norms.max():.6f}"
    )
    print(f"model={settings.embed_model}")
    return chunks, vectors


def load_embeddings() -> tuple[list[Chunk], np.ndarray]:
    chunks = read_chunks()
    embeddings_path = settings.processed_dir / EMBEDDINGS_NAME
    ids_path = settings.processed_dir / EMBEDDING_IDS_NAME
    if not embeddings_path.exists():
        raise IndexingError(f"{embeddings_path} not found; run --stage embed first")
    if not ids_path.exists():
        raise IndexingError(f"{ids_path} not found; run --stage embed first")

    vectors = np.asarray(np.load(embeddings_path), dtype=np.float32)
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise IndexingError(f"{ids_path}: expected a JSON list of chunk ids")
    expected = [chunk.chunk_id for chunk in chunks]
    if ids != expected:
        raise IndexingError(
            f"{ids_path} does not match chunks.jsonl order; run --stage embed again"
        )
    if vectors.shape != (len(chunks), EMBED_DIM):
        raise IndexingError(
            f"embeddings shape {vectors.shape} != ({len(chunks)}, {EMBED_DIM})"
        )
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise IndexingError("embeddings.npy contains non-normalized vectors")
    return chunks, vectors


def build_index(rebuild: bool) -> None:
    chunks, vectors = load_embeddings()
    collection = indexer.upsert_chunks(chunks, vectors, rebuild=rebuild)
    report = indexer.self_retrieval_check(
        collection,
        vectors,
        [chunk.chunk_id for chunk in chunks],
    )

    print(f"\nchroma -> {settings.chroma_path}")
    print(f"collection={settings.collection} count={collection.count()}")
    print(
        f"self_retrieval={report['accuracy']:.3f} "
        f"({report['hits']}/{report['total']})"
    )


def build_all(refresh: bool, rebuild: bool) -> None:
    if rebuild:
        drop_derived("all")
    build_pages(refresh=refresh)
    build_chunks()
    build_embeddings()
    build_index(rebuild=rebuild)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build GrowwChatbot RAG artifacts")
    parser.add_argument("--stage", choices=STAGES, default="pages")
    parser.add_argument("--refresh", action="store_true", help="re-fetch pages from Groww")
    parser.add_argument("--rebuild", action="store_true", help="drop derived artifacts first")
    args = parser.parse_args(argv)

    configure_logging()
    settings.ensure_dirs()

    try:
        if args.stage == "pages":
            if args.rebuild:
                drop_derived("pages")
            build_pages(refresh=args.refresh)
        elif args.stage == "chunks":
            if args.rebuild:
                drop_derived("chunks")
            if args.refresh:
                print(
                    "note: --refresh only applies to --stage pages; using the existing pages.jsonl.",
                    file=sys.stderr,
                )
            build_chunks()
        elif args.stage == "embed":
            if args.rebuild:
                drop_derived("embed")
            if args.refresh:
                print(
                    "note: --refresh only applies to --stage pages; using the existing chunks.jsonl.",
                    file=sys.stderr,
                )
            build_embeddings()
        elif args.stage == "index":
            if args.refresh:
                print(
                    "note: --refresh only applies to --stage pages; using the existing embeddings.",
                    file=sys.stderr,
                )
            build_index(rebuild=args.rebuild)
        elif args.stage == "all":
            build_all(refresh=args.refresh, rebuild=args.rebuild)
    except GrowwChatbotError as exc:
        log.error("build_failed", stage=args.stage, error=str(exc))
        print(f"\nBuild failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
