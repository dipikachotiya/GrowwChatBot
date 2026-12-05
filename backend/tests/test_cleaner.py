"""Cleaner rules: required sections, no chrome, NAV dates, table shape.

Fixtures are the five cached Groww pages under ``backend/tests/fixtures``.
No test in this module touches the network.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from app.config import CorpusDocument, get_corpus
from app.models.schemas import SectionName
from app.rag.cleaner import (
    REQUIRED_SECTIONS,
    clean_page,
    clean_text,
    parse_nav_date,
    text_fingerprint,
)
from app.rag.loader import RawPage

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CORPUS = get_corpus()
FETCHED_AT = "2026-12-03T08:28:16+05:30"
ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"

# Chrome that must never reach the corpus. Matching is case-insensitive.
FORBIDDEN = (
    "compare similar funds",
    "top holdings",
    "holdings",
    "returns and rankings",
    "returns & rankings",
    "sip calculator",
    "1y returns",
    "3y returns",
    "5y returns",
    "10y returns",
    "view all",
    "see more",
    "download the app",
    "invest now",
    "add to portfolio",
    "rating",
)


def _raw(doc: CorpusDocument) -> RawPage:
    html_path = FIXTURES / f"{doc.doc_id}.html"
    return RawPage(
        doc_id=doc.doc_id,
        requested_url=doc.url,
        final_url=doc.url,
        status=200,
        fetched_at=FETCHED_AT,
        content_hash="sha256:" + "0" * 64,
        html=html_path.read_text(encoding="utf-8"),
        from_cache=True,
        html_path=html_path,
    )


def _required(doc: CorpusDocument) -> set[SectionName]:
    if doc.role == "amc":
        return REQUIRED_SECTIONS["amc"]
    if doc.role == "elss":
        return REQUIRED_SECTIONS["elss"]
    return REQUIRED_SECTIONS["scheme"]


@pytest.mark.parametrize("doc", CORPUS.documents, ids=[doc.doc_id for doc in CORPUS.documents])
def test_required_sections_present(doc: CorpusDocument) -> None:
    record = clean_page(_raw(doc), doc)
    present = {section.section for section in record.sections}
    assert _required(doc) <= present
    assert record.title
    assert record.fund_name == doc.display_name
    assert record.fetched_at == FETCHED_AT


@pytest.mark.parametrize("doc", CORPUS.documents, ids=[doc.doc_id for doc in CORPUS.documents])
def test_sections_are_ordered_and_non_empty(doc: CorpusDocument) -> None:
    record = clean_page(_raw(doc), doc)
    assert [section.ordinal for section in record.sections] == list(
        range(len(record.sections))
    )
    assert all(section.text.strip() for section in record.sections)
    assert all(section.heading.strip() for section in record.sections)


@pytest.mark.parametrize("doc", CORPUS.documents, ids=[doc.doc_id for doc in CORPUS.documents])
def test_no_chrome_leaks(doc: CorpusDocument) -> None:
    record = clean_page(_raw(doc), doc)
    blob = "\n".join(section.text for section in record.sections).lower()
    for phrase in FORBIDDEN:
        assert phrase not in blob, f"{doc.doc_id}: leaked {phrase!r}"


@pytest.mark.parametrize("doc", CORPUS.documents, ids=[doc.doc_id for doc in CORPUS.documents])
def test_no_zero_width_characters(doc: CorpusDocument) -> None:
    record = clean_page(_raw(doc), doc)
    blob = "".join(section.text for section in record.sections)
    assert not any(char in blob for char in ZERO_WIDTH)


@pytest.mark.parametrize("doc", CORPUS.documents, ids=[doc.doc_id for doc in CORPUS.documents])
def test_table_sections_keep_label_value_shape(doc: CorpusDocument) -> None:
    record = clean_page(_raw(doc), doc)
    table_sections = {
        SectionName.min_investment,
        SectionName.exit_load,
        SectionName.fund_house,
        SectionName.scheme_list,
    }
    for section in record.sections:
        if section.section not in table_sections:
            continue
        for line in section.text.splitlines():
            assert ":" in line, f"{doc.doc_id}/{section.section.value}: bare cell {line!r}"


@pytest.mark.parametrize("doc", CORPUS.documents, ids=[doc.doc_id for doc in CORPUS.documents])
def test_nav_date_is_parsed_or_absent_for_amc(doc: CorpusDocument) -> None:
    record = clean_page(_raw(doc), doc)
    if doc.role == "amc":
        assert record.nav_date is None
        return

    assert record.nav_date is not None
    assert date.fromisoformat(record.nav_date)
    overview = next(
        section for section in record.sections if section.section is SectionName.overview
    )
    assert record.nav_date in overview.text


@pytest.mark.parametrize("doc", CORPUS.documents, ids=[doc.doc_id for doc in CORPUS.documents])
def test_overview_uses_fund_level_aum(doc: CorpusDocument) -> None:
    if doc.role == "amc":
        return
    record = clean_page(_raw(doc), doc)
    overview = next(
        section for section in record.sections if section.section is SectionName.overview
    )
    assert "Fund size (AUM): ₹" in overview.text
    assert "Asset Under Management(AUM)" not in overview.text
    assert "₹9,33,671.14" not in overview.text


def test_parse_nav_date_variants() -> None:
    assert parse_nav_date("27 Nov '26") == "2026-11-27"
    assert parse_nav_date("02 Dec 2026") == "2026-12-02"
    assert parse_nav_date("27 Nov 26") == "2026-11-27"
    assert parse_nav_date("31 Feb '26") is None
    assert parse_nav_date("not a date") is None
    assert parse_nav_date(None) is None


def test_clean_text_normalizes_currency_and_zero_width() -> None:
    assert clean_text("Rs. 500\u200b") == "₹500"
    assert clean_text("Rs 500") == "₹500"
    assert clean_text("₹ 1,576.72") == "₹1,576.72"
    assert clean_text("  a   b  ") == "a b"
    assert "\u200b" not in clean_text("a\u200bb")


def test_fingerprint_is_stable_across_runs() -> None:
    doc = CORPUS.by_slug["hdfc_elss"]
    first = clean_page(_raw(doc), doc)
    second = clean_page(_raw(doc), doc)
    assert text_fingerprint(first) == text_fingerprint(second)
