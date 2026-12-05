"""Contract tests for the Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    Chunk,
    Citation,
    GoldenItem,
    HealthResponse,
    RetrievalHit,
    SectionName,
)


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="hdfc_elss::lock_in::0",
        doc_id="hdfc_elss",
        fund_slug="hdfc_elss",
        fund_name="HDFC ELSS Tax Saver Fund Direct Plan Growth",
        section=SectionName.lock_in,
        section_title="ELSS lock-in",
        text="ELSS • 3Y Lock-in. Equity ELSS. Very High Risk.",
        embed_text=(
            "Fund: HDFC ELSS Tax Saver Fund Direct Plan Growth | "
            "Section: ELSS lock-in | ELSS • 3Y Lock-in. Equity ELSS. Very High Risk."
        ),
        url="https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        fetched_at="2026-11-29T10:12:00+05:30",
        nav_date="2026-11-27",
        content_hash="sha256:abc",
        char_count=58,
        token_estimate=15,
        ordinal=0,
    )


def test_chunk_round_trip() -> None:
    chunk = _chunk()
    data = chunk.model_dump(mode="json")
    assert data["section"] == "lock_in"
    assert data["chunk_id"] == "hdfc_elss::lock_in::0"
    assert Chunk.model_validate(data).embed_text.startswith("Fund: ")


def test_chat_request_trims_and_rejects_blank() -> None:
    assert ChatRequest(message="  hi  ").message == "hi"
    with pytest.raises(ValidationError):
        ChatRequest(message="   ")
    with pytest.raises(ValidationError):
        ChatRequest(message="x" * 1001)


def test_chat_request_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", unexpected=True)  # type: ignore[call-arg]


def test_retrieval_hit_score_bounds() -> None:
    with pytest.raises(ValidationError):
        RetrievalHit(
            chunk_id="x",
            score=1.1,
            fund_slug="hdfc_elss",
            section="lock_in",
        )


def test_chat_response_serializes() -> None:
    response = ChatResponse(
        request_id="req_01H",
        answer="HDFC ELSS Tax Saver Fund has a lock-in of 3 years.",
        citation=Citation(
            url="https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
            title="HDFC ELSS Tax Saver Fund Direct Plan Growth",
            section="lock_in",
            last_updated="2026-11-29",
        ),
        retrieval=[
            RetrievalHit(
                chunk_id="hdfc_elss::lock_in::0",
                score=0.91,
                fund_slug="hdfc_elss",
                section="lock_in",
            )
        ],
        stages={"retrieval_ms": 18.0},
        model="qwen/qwen3.8-27b",
    )
    data = response.model_dump(mode="json")
    assert data["refused"] is False
    assert data["citation"]["url"].startswith("https://groww.in/")
    assert data["retrieval"][0]["score"] == 0.91


def test_health_response() -> None:
    health = HealthResponse(
        status="ok",
        model_loaded=False,
        collection_count=0,
        llm_reachable=False,
        corpus_docs=5,
        version="0.1.0",
    )
    assert health.model_dump()["corpus_docs"] == 5


def test_golden_item() -> None:
    item = GoldenItem(
        id="g01",
        question="Expense ratio of HDFC Large Cap Fund?",
        expected_intent="fact",
        expected_fund="hdfc_large_cap",
        expected_sections=["expense_ratio"],
        expected_contains=["0.99"],
        must_not_contain=["should"],
        expect_citation="https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    )
    assert item.expected_sections == [SectionName.expense_ratio]
