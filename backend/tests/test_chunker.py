"""P2 chunker tests: section-first sizing, tables, IDs, determinism."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from app.config import get_corpus, settings
from app.errors import ChunkingError
from app.models.schemas import PageRecord, PageSection, SectionName
from app.rag import tokens
from app.rag.chunker import (
    MAX_EMBED_TOKENS,
    SECTION_TITLES,
    build_report,
    chunk_pages,
    embed_header,
    validate_chunk_count,
)
from app.rag.loader import sha256_text

FETCHED_AT = "2026-12-03T09:00:00+05:30"
ID_PATTERN = re.compile(r"^[a-z0-9_]+::[a-z_]+::\d+$")


def fake_counter(text: str) -> int:
    """Deterministic stand-in for the MiniLM tokenizer (~4 chars/token)."""
    return max(1, math.ceil(len(text) / 4))


def _section(
    section: SectionName,
    text: str,
    *,
    heading: str | None = None,
    ordinal: int = 0,
) -> PageSection:
    return PageSection(
        section=section,
        heading=heading or section.value,
        text=text,
        ordinal=ordinal,
    )


def _page(
    doc_id: str = "hdfc_elss",
    role: str = "elss",
    sections: list[PageSection] | None = None,
) -> PageRecord:
    doc = get_corpus().by_slug[doc_id]
    return PageRecord(
        doc_id=doc.doc_id,
        url=doc.url,
        title=doc.display_name,
        fund_slug=doc.fund_slug,
        fund_name=doc.display_name,
        role=role,
        fetched_at=FETCHED_AT,
        nav_date=None if role == "amc" else "2026-12-02",
        content_hash="sha256:" + "0" * 64,
        sections=sections or [],
    )


def _long_prose(sentences: int = 60) -> str:
    return " ".join(
        f"Sentence {index:03d} explains fund rule number {index} in plain words."
        for index in range(1, sentences + 1)
    )


def _scheme_rows(count: int = 30) -> list[str]:
    return [
        f"HDFC Test Fund {index:02d} | Category: Equity | Risk: High Risk | "
        f"NAV: ₹{100 + index}.00 | Expense ratio: 1.{index % 10}0% | "
        f"Fund size: ₹{1000 + index}"
        for index in range(count)
    ]


# --------------------------------------------------------------------------- #
# Sizing
# --------------------------------------------------------------------------- #
def test_short_section_is_one_chunk() -> None:
    section = _section(
        SectionName.lock_in,
        "ELSS lock-in: 3 years.",
        heading="ELSS lock-in",
    )
    batch = chunk_pages([_page(sections=[section])], counter=fake_counter)

    assert len(batch.chunks) == 1
    chunk = batch.chunks[0]
    assert chunk.chunk_id == "hdfc_elss::lock_in::0"
    assert chunk.ordinal == 0
    assert chunk.token_estimate <= MAX_EMBED_TOKENS


def test_long_prose_splits_with_overlap() -> None:
    section = _section(SectionName.overview, _long_prose(), heading="About the fund")
    batch = chunk_pages([_page(sections=[section])], counter=fake_counter)

    assert len(batch.chunks) > 1
    assert [chunk.ordinal for chunk in batch.chunks] == list(range(len(batch.chunks)))
    assert all(chunk.token_estimate <= MAX_EMBED_TOKENS for chunk in batch.chunks)
    assert len({chunk.chunk_id for chunk in batch.chunks}) == len(batch.chunks)

    # Recursive splitter overlap: the tail of one chunk reappears in the next.
    assert batch.chunks[0].text[-40:] in batch.chunks[1].text


def test_small_table_stays_whole() -> None:
    text = (
        "Min. for 1st investment: ₹500\n"
        "Min. for 2nd investment: ₹500\n"
        "Min. for SIP: ₹500"
    )
    section = _section(SectionName.min_investment, text, heading="Minimum investments")
    batch = chunk_pages([_page(sections=[section])], counter=fake_counter)

    assert len(batch.chunks) == 1
    assert batch.chunks[0].text == text


def test_large_table_keeps_header_and_whole_rows() -> None:
    heading = "List of HDFC Mutual Fund schemes"
    rows = _scheme_rows(30)
    section = _section(
        SectionName.scheme_list,
        "\n".join(rows),
        heading=heading,
    )
    page = _page(doc_id="hdfc_amc", role="amc", sections=[section])
    batch = chunk_pages([page], counter=fake_counter)

    assert len(batch.chunks) > 1
    assert all(chunk.token_estimate <= MAX_EMBED_TOKENS for chunk in batch.chunks)

    allowed_lines = {heading, *rows}
    for chunk in batch.chunks:
        lines = chunk.text.splitlines()
        assert lines[0] == heading, "every table group must keep its header"
        assert set(lines) <= allowed_lines, "a table row was split mid-row"

    emitted = [line for chunk in batch.chunks for line in chunk.text.splitlines()]
    for row in rows:
        assert emitted.count(row) == 1


# --------------------------------------------------------------------------- #
# Metadata and IDs
# --------------------------------------------------------------------------- #
def test_ids_and_metadata_are_real() -> None:
    page = _page(
        sections=[
            _section(SectionName.lock_in, "ELSS lock-in: 3 years.", heading="ELSS lock-in")
        ]
    )
    batch = chunk_pages([page], counter=fake_counter)
    chunk = batch.chunks[0]

    assert ID_PATTERN.fullmatch(chunk.chunk_id)
    assert chunk.chunk_id == f"{page.fund_slug}::{chunk.section.value}::{chunk.ordinal}"
    assert chunk.doc_id == page.doc_id
    assert chunk.fund_slug == page.fund_slug
    assert chunk.fund_name == page.fund_name
    assert chunk.section_title == SECTION_TITLES[SectionName.lock_in]
    assert chunk.embed_text == embed_header(page.fund_name, chunk.section_title) + chunk.text
    assert chunk.embed_text.startswith("Fund: ")
    assert "| Section: " in chunk.embed_text
    assert chunk.embed_text.endswith(chunk.text)
    assert chunk.url == page.url
    assert chunk.source_domain == "groww.in"
    assert chunk.fetched_at == page.fetched_at
    assert chunk.nav_date == page.nav_date
    assert chunk.content_hash == sha256_text(chunk.text)
    assert chunk.char_count == len(chunk.text)
    assert chunk.token_estimate == fake_counter(chunk.embed_text)


def test_embed_header_shape() -> None:
    assert (
        embed_header("HDFC ELSS", "ELSS lock-in")
        == "Fund: HDFC ELSS | Section: ELSS lock-in | "
    )


def test_chunking_is_deterministic() -> None:
    page = _page(
        sections=[
            _section(SectionName.overview, _long_prose(), heading="About the fund"),
            _section(SectionName.exit_load, "Exit load: Nil.", heading="Exit load", ordinal=1),
        ]
    )
    first = chunk_pages([page], counter=fake_counter)
    second = chunk_pages([page], counter=fake_counter)

    assert [chunk.model_dump() for chunk in first.chunks] == [
        chunk.model_dump() for chunk in second.chunks
    ]
    assert [chunk.chunk_id for chunk in first.chunks] == [
        chunk.chunk_id for chunk in second.chunks
    ]


# --------------------------------------------------------------------------- #
# Count validation
# --------------------------------------------------------------------------- #
def test_count_validation_rejects_tiny_batch() -> None:
    batch = chunk_pages(
        [_page(sections=[_section(SectionName.lock_in, "ELSS lock-in: 3 years.")])],
        counter=fake_counter,
    )
    with pytest.raises(ChunkingError, match="hard range"):
        validate_chunk_count(batch)


# --------------------------------------------------------------------------- #
# Real P1 artifact
# --------------------------------------------------------------------------- #
def _load_pages() -> list[PageRecord]:
    path = settings.processed_dir / "pages.jsonl"
    if not path.exists():
        pytest.skip("pages.jsonl missing; run --stage pages first")
    return [
        PageRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_real_corpus_chunks_cover_required_sections() -> None:
    pages = _load_pages()
    batch = chunk_pages(pages, counter=fake_counter)
    validate_chunk_count(batch)

    assert 40 <= len(batch.chunks) <= 150
    assert all(chunk.token_estimate <= MAX_EMBED_TOKENS for chunk in batch.chunks)
    assert len({chunk.chunk_id for chunk in batch.chunks}) == len(batch.chunks)

    corpus = get_corpus()
    allowed_urls = {doc.url for doc in corpus.documents}
    scheme_required = {
        "overview",
        "objective",
        "benchmark",
        "expense_ratio",
        "exit_load",
        "min_investment",
        "risk",
        "fund_house",
        "managers",
    }
    for page in pages:
        sections = {chunk.section.value for chunk in batch.chunks if chunk.doc_id == page.doc_id}
        if page.role == "amc":
            assert {"amc_profile", "scheme_list"} <= sections
        else:
            assert scheme_required <= sections
            if page.role == "elss":
                assert "lock_in" in sections

    for chunk in batch.chunks:
        assert chunk.url in allowed_urls
        assert chunk.embed_text.startswith("Fund: ")
        assert "| Section: " in chunk.embed_text

    report = build_report(batch)
    assert report["total_chunks"] == len(batch.chunks)
    assert report["max_token_estimate"] == max(
        chunk.token_estimate for chunk in batch.chunks
    )
    assert sum(report["per_doc"].values()) == len(batch.chunks)
    assert sum(report["per_section"].values()) == len(batch.chunks)
    if len(batch.chunks) < 60:
        assert any("chunk_count_below_estimate" in warning for warning in report["warnings"])


# --------------------------------------------------------------------------- #
# Token counter
# --------------------------------------------------------------------------- #
class _FakeTokenizer:
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        verbose: bool = False,
    ) -> list[int]:
        return [0] * len(text.split())


def test_token_counter_uses_cached_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokens, "load_tokenizer", lambda: _FakeTokenizer())
    assert tokens.count_tokens("one two three") == 3


def test_token_counter_falls_back_to_heuristic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokens, "load_tokenizer", lambda: None)
    assert tokens.count_tokens("a" * 400) == 100
    assert tokens.tokenizer_available() is False


def test_real_tokenizer_counts_known_string() -> None:
    if not tokens.tokenizer_available():
        pytest.skip("MiniLM tokenizer is not cached")
    # The heuristic would return 3 for 11 characters; the real tokenizer
    # returns 4 including [CLS] and [SEP]. This proves the cache is used.
    assert tokens.count_tokens("hello world") == 4
