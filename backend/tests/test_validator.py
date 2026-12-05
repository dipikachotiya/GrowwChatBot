"""P5c — validator tests: length, advice, performance, grounding, citations."""

from __future__ import annotations

from decimal import Decimal

from app.guardrails.validator import (
    extract_numbers,
    split_sentences,
    truncate_sentences,
    validate_answer,
)
from app.models.schemas import RetrievedChunk, SectionName


def _chunk(
    chunk_id: str = "hdfc_elss::expense_ratio::0",
    *,
    section: SectionName = SectionName.expense_ratio,
    text: str = "Expense ratio: 0.98%.",
    score: float = 0.9,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="hdfc_elss",
        fund_slug="hdfc_elss",
        fund_name="HDFC ELSS Tax Saver Fund Direct Plan Growth",
        section=section,
        section_title=section.value.replace("_", " ").title(),
        text=text,
        url="https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        source_domain="groww.in",
        fetched_at="2026-12-03T09:00:00+05:30",
        nav_date="2026-12-02",
        ordinal=0,
        score=score,
    )


def test_sentence_split_ignores_decimals_and_rupee_amounts() -> None:
    text = "The expense ratio is 0.98%. The minimum is ₹1,00,000.50. Done."
    assert split_sentences(text) == [
        "The expense ratio is 0.98%.",
        "The minimum is ₹1,00,000.50.",
        "Done.",
    ]


def test_four_sentences_truncate_to_three() -> None:
    answer = "One. Two. Three. Four."
    result = validate_answer(answer, chunks=[_chunk(text="One. Two. Three. Four.")])
    assert result.ok is True
    assert result.action == "truncate"
    assert result.answer == "One. Two. Three."
    assert "length" in result.failures


def test_advice_triggers_regeneration() -> None:
    result = validate_answer("You should buy HDFC ELSS.", chunks=[_chunk()])
    assert result.ok is False
    assert result.action == "regenerate"
    assert "advice" in result.failures


def test_grounding_failure_for_wrong_percentage() -> None:
    result = validate_answer(
        "HDFC ELSS has an expense ratio of 0.99%.",
        chunks=[_chunk(text="Expense ratio: 0.98%.")],
    )
    assert result.ok is False
    assert result.action == "regenerate"
    assert "grounding" in result.failures


def test_performance_without_grounding_deflects() -> None:
    result = validate_answer(
        "The fund's CAGR is high.",
        chunks=[_chunk(text="Expense ratio: 0.98%.")],
    )
    assert result.ok is False
    assert result.action == "deflect"
    assert "performance" in result.failures


def test_factual_tax_note_is_not_performance() -> None:
    context = _chunk(
        section=SectionName.exit_load,
        text=(
            "Exit load: Nil. Tax implication: If you redeem within one year, "
            "returns are taxed at 20%."
        ),
    )
    result = validate_answer(
        "Exit load: Nil. Tax implication: If you redeem within one year, returns are taxed at 20%.",
        chunks=[context],
    )
    assert "performance" not in result.failures
    assert result.ok is True


def test_pii_echo_returns_privacy_template() -> None:
    result = validate_answer(
        "My PAN is ABCDE1234F.",
        chunks=[_chunk()],
    )
    assert result.ok is False
    assert result.action == "privacy_template"
    assert result.redacted is True
    assert "ABCDE1234F" not in (result.answer or "")


def test_empty_answer_is_not_covered() -> None:
    result = validate_answer("", answered=False, chunks=[_chunk()])
    assert result.ok is False
    assert result.action == "not_covered"


def test_no_chunks_is_not_covered() -> None:
    result = validate_answer("The expense ratio is 0.98%.", chunks=[])
    assert result.ok is False
    assert result.action == "not_covered"


def test_invalid_citation_is_replaced_with_top_hit() -> None:
    chunk = _chunk()
    result = validate_answer(
        "The expense ratio is 0.98%.",
        used_chunk_ids=["bogus"],
        chunks=[chunk],
    )
    assert result.ok is True
    assert result.action == "replace_citation"
    assert "citation" in result.failures
    assert result.citation_chunk_id == chunk.chunk_id
    assert result.used_chunk_ids == [chunk.chunk_id]


def test_extract_numbers_normalizes_commas_and_rupees() -> None:
    assert extract_numbers("₹1,00,000.50 and 0.98%") == {Decimal("100000.50"), Decimal("0.98")}


def test_truncate_sentences_preserves_three_complete_sentences() -> None:
    assert truncate_sentences("A. B. C. D.") == "A. B. C."
    assert truncate_sentences("A. B.") == "A. B."
