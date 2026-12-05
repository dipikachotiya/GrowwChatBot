"""Conversational layer tests — greetings/thanks/goodbyes/capabilities."""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

import pytest

from app.guardrails.conversation import detect_conversation_kind
from app.models.schemas import RefusalReason, RetrievalResult, RetrievedChunk, SectionName
from app.rag import pipeline
from app.rag.templates import get_template


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="hdfc_elss::expense_ratio::0",
        doc_id="hdfc_elss",
        fund_slug="hdfc_elss",
        fund_name="HDFC ELSS Tax Saver Fund Direct Plan Growth",
        section=SectionName.expense_ratio,
        section_title="Expense Ratio",
        text="Expense ratio: 0.98%.",
        url="https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        source_domain="groww.in",
        fetched_at="2026-12-03T09:00:00+05:30",
        nav_date="2026-12-02",
        ordinal=0,
        score=0.9,
    )


def _retrieval(chunks: Sequence[RetrievedChunk]) -> RetrievalResult:
    return RetrievalResult(
        query_hash="sha256:test",
        fund_slug="hdfc_elss",
        sections=[chunk.section for chunk in chunks],
        guard=None,
        threshold=0.3,
        top_k=8,
        candidates=list(chunks),
        chunks=list(chunks),
        reason=None,
        retrieval_ms=1.0,
    )


def _no_retrieve(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("retrieval must not run for conversational messages")


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("Hi", "greeting"),
        ("Hello!", "greeting"),
        ("hey there", "greeting"),
        ("Good morning", "greeting"),
        ("Thanks", "thanks"),
        ("Thank you!", "thanks"),
        ("thanks so much", "thanks"),
        ("Bye", "goodbye"),
        ("Goodbye", "goodbye"),
        ("see you later", "goodbye"),
        ("What can you do?", "capabilities"),
        ("How can you help me?", "capabilities"),
        ("Who are you?", "capabilities"),
    ],
)
def test_detect_conversation_kind(message: str, kind: str) -> None:
    assert detect_conversation_kind(message) == kind


@pytest.mark.parametrize(
    "message",
    [
        "Hi, what is the exit load?",
        "Hello, should I buy HDFC Mid Cap Fund?",
        "What is the expense ratio of HDFC Flexi Cap Fund?",
        "What can you do about the expense ratio?",
    ],
)
def test_non_conversational_messages_fall_through(message: str) -> None:
    assert detect_conversation_kind(message) is None


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("Hello!", "greeting"),
        ("Thanks", "thanks"),
        ("Goodbye", "goodbye"),
        ("What can you do?", "capabilities"),
    ],
)
def test_conversational_short_circuits_without_retrieval(
    message: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "retrieve", _no_retrieve)

    response = asyncio.run(pipeline.answer_question(message, offline=True))

    assert response.answer == get_template(kind).body
    assert response.refused is False
    assert response.refusal_reason is None
    assert response.citation is None
    assert response.retrieval == []
    assert response.model == "conversational"
    assert response.stages["retrieval_ms"] == 0.0
    assert response.stages["generation_ms"] == 0.0


def test_greeting_text_is_the_groww_welcome() -> None:
    assert get_template("greeting").body == (
        "Hi! Welcome to Groww. I'm your AI assistant for HDFC Mutual Funds. "
        "How can I help you today?"
    )


def test_pii_still_wins_over_greeting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "retrieve", _no_retrieve)

    response = asyncio.run(
        pipeline.answer_question("Hi, my PAN is ABCDE1234F", offline=True)
    )

    assert response.refused is True
    assert response.refusal_reason is RefusalReason.pii
    assert "ABCDE1234F" not in response.answer


def test_advice_still_refused_with_greeting_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline, "retrieve", _no_retrieve)

    response = asyncio.run(
        pipeline.answer_question("Hello, should I buy HDFC Mid Cap Fund?", offline=True)
    )

    assert response.refused is True
    assert response.refusal_reason is RefusalReason.advice


def test_greeting_with_question_reaches_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pipeline, "retrieve", lambda *a, **k: _retrieval([_chunk()])
    )

    response = asyncio.run(
        pipeline.answer_question(
            "Hi, what is the expense ratio of HDFC ELSS Tax Saver Fund?",
            offline=True,
        )
    )

    assert response.answer != get_template("greeting").body
    assert response.citation is not None
    assert response.citation.url.endswith(
        "/hdfc-elss-tax-saver-fund-direct-plan-growth"
    )


def test_capabilities_with_fact_topic_reaches_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pipeline, "retrieve", lambda *a, **k: _retrieval([_chunk()])
    )

    response = asyncio.run(
        pipeline.answer_question(
            "What can you do about the expense ratio?", offline=True
        )
    )

    assert response.citation is not None
    assert response.model == "extractive"
