"""P3 indexer tests: Chroma upsert/rebuild, metadata, filters, self-retrieval."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.errors import IndexingError
from app.models.schemas import Chunk, SectionName
from app.rag import indexer
from app.rag.embedder import EMBED_DIM


@pytest.fixture(autouse=True)
def _release_clients() -> None:
    yield
    indexer.clear_client_cache()
    gc.collect()


def _chunk(
    index: int,
    *,
    fund_slug: str = "hdfc_elss",
    section: SectionName = SectionName.exit_load,
    nav_date: str | None = "2026-12-02",
) -> Chunk:
    return Chunk(
        chunk_id=f"{fund_slug}::{section.value}::{index}",
        doc_id=fund_slug,
        fund_slug=fund_slug,
        fund_name="HDFC Test Fund Direct Growth",
        section=section,
        section_title="Exit load",
        text=f"Fact number {index} for {fund_slug}.",
        embed_text=f"Fund: HDFC Test Fund | Section: Exit load | Fact number {index}.",
        url="https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        source_domain="groww.in",
        fetched_at="2026-12-03T09:00:00+05:30",
        nav_date=nav_date,
        content_hash="sha256:" + "0" * 64,
        char_count=30,
        token_estimate=12,
        ordinal=index,
    )


def _vectors(count: int) -> np.ndarray:
    vectors = np.zeros((count, EMBED_DIM), dtype=np.float32)
    for index in range(count):
        vectors[index, index] = 1.0
    return vectors


def _upsert(
    tmp_path: Path,
    chunks: list[Chunk],
    *,
    name: str = "test_v1",
    rebuild: bool = True,
) -> Any:
    return indexer.upsert_chunks(
        chunks,
        _vectors(len(chunks)),
        path=tmp_path / "chroma",
        name=name,
        rebuild=rebuild,
    )


def test_upsert_count_and_metadata_roundtrip(tmp_path: Path) -> None:
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    collection = _upsert(tmp_path, chunks)

    assert collection.count() == 3
    got = collection.get(
        ids=[chunks[0].chunk_id],
        include=["metadatas", "documents"],
    )
    assert got["ids"] == [chunks[0].chunk_id]
    assert got["documents"] == [chunks[0].text]
    metadata = got["metadatas"][0]
    assert metadata["chunk_id"] == chunks[0].chunk_id
    assert metadata["doc_id"] == "hdfc_elss"
    assert metadata["fund_slug"] == "hdfc_elss"
    assert metadata["section"] == "exit_load"
    assert metadata["section_title"] == "Exit load"
    assert metadata["url"] == chunks[0].url
    assert metadata["fetched_at"] == chunks[0].fetched_at
    assert metadata["nav_date"] == "2026-12-02"
    assert metadata["source_domain"] == "groww.in"
    assert metadata["ordinal"] == 0


def test_missing_nav_date_is_stored_as_empty_string(tmp_path: Path) -> None:
    chunk = _chunk(0, fund_slug="hdfc_amc", section=SectionName.amc_profile, nav_date=None)
    collection = _upsert(tmp_path, [chunk])
    metadata = collection.get(ids=[chunk.chunk_id], include=["metadatas"])["metadatas"][0]
    assert metadata["nav_date"] == ""


def test_upsert_same_ids_does_not_duplicate(tmp_path: Path) -> None:
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    _upsert(tmp_path, chunks)
    collection = _upsert(tmp_path, chunks, rebuild=False)
    assert collection.count() == 3


def test_rebuild_removes_stale_ids(tmp_path: Path) -> None:
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    _upsert(tmp_path, chunks)

    collection = _upsert(tmp_path, chunks[:2], rebuild=True)
    assert collection.count() == 2
    assert set(collection.get()["ids"]) == {chunks[0].chunk_id, chunks[1].chunk_id}


def test_incremental_upsert_with_stale_ids_fails(tmp_path: Path) -> None:
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    _upsert(tmp_path, chunks)

    with pytest.raises(IndexingError, match="expected 2"):
        _upsert(tmp_path, chunks[:2], rebuild=False)


def test_query_with_explicit_vector_returns_expected_id(tmp_path: Path) -> None:
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    collection = _upsert(tmp_path, chunks)
    vectors = _vectors(len(chunks))

    result = collection.query(
        query_embeddings=[vectors[1].tolist()],
        n_results=1,
        include=["metadatas", "distances"],
    )
    assert result["ids"][0][0] == chunks[1].chunk_id
    assert result["distances"][0][0] < 1e-5


def test_metadata_filter_returns_only_requested_fund(tmp_path: Path) -> None:
    chunks = [
        _chunk(0, fund_slug="hdfc_elss"),
        _chunk(1, fund_slug="hdfc_elss"),
        _chunk(2, fund_slug="hdfc_mid_cap"),
    ]
    collection = _upsert(tmp_path, chunks)

    got = collection.get(where={"fund_slug": "hdfc_elss"})
    assert set(got["ids"]) == {chunks[0].chunk_id, chunks[1].chunk_id}


def test_versioned_collection_names_are_separate(tmp_path: Path) -> None:
    chunks = [_chunk(0), _chunk(1)]
    first = _upsert(tmp_path, chunks, name="test_v1")
    second = _upsert(tmp_path, chunks, name="test_v2")

    assert first.name == "test_v1"
    assert second.name == "test_v2"
    assert first.count() == 2
    assert second.count() == 2


def test_self_retrieval_accuracy(tmp_path: Path) -> None:
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    collection = _upsert(tmp_path, chunks)

    report = indexer.self_retrieval_check(
        collection,
        _vectors(len(chunks)),
        [chunk.chunk_id for chunk in chunks],
        sample_size=10,
    )
    assert report["accuracy"] == 1.0
    assert report["hits"] == 3
    assert report["total"] == 3
    assert report["misses"] == []


def test_missing_collection_count_is_zero(tmp_path: Path) -> None:
    assert indexer.collection_count(path=tmp_path / "empty", name="missing_v1") == 0


def test_length_mismatch_is_rejected(tmp_path: Path) -> None:
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    with pytest.raises(IndexingError, match="shape"):
        indexer.upsert_chunks(
            chunks,
            _vectors(2),
            path=tmp_path / "chroma",
            name="test_v1",
            rebuild=True,
        )


def test_duplicate_chunk_ids_are_rejected(tmp_path: Path) -> None:
    duplicate = _chunk(0)
    with pytest.raises(IndexingError, match="duplicate"):
        indexer.upsert_chunks(
            [duplicate, duplicate],
            _vectors(2),
            path=tmp_path / "chroma",
            name="test_v1",
            rebuild=True,
        )


def test_non_normalized_vectors_are_rejected(tmp_path: Path) -> None:
    chunks = [_chunk(0)]
    vectors = np.zeros((1, EMBED_DIM), dtype=np.float32)
    vectors[0, 0] = 2.0
    with pytest.raises(IndexingError, match="normalized"):
        indexer.upsert_chunks(
            chunks,
            vectors,
            path=tmp_path / "chroma",
            name="test_v1",
            rebuild=True,
        )
