"""P5b — prompt and citation/extractive assembly tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.models.schemas import PageRecord, RetrievedChunk, SectionName
from app.rag import answer, prompt


def _chunk(
    *,
    chunk_id: str = "hdfc_elss::lock_in::0",
    section: SectionName = SectionName.lock_in,
    text: str = "ELSS lock-in: 3 years.",
    score: float = 0.9,
    fund_slug: str = "hdfc_elss",
    fund_name: str = "HDFC ELSS Tax Saver Fund Direct Plan Growth",
    url: str = "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
    fetched_at: str = "2026-12-03T09:00:00+05:30",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=fund_slug,
        fund_slug=fund_slug,
        fund_name=fund_name,
        section=section,
        section_title=section.value.replace("_", " ").title(),
        text=text,
        url=url,
        source_domain="groww.in",
        fetched_at=fetched_at,
        nav_date="2026-12-02",
        ordinal=0,
        score=score,
    )


def test_prompt_snapshot_contains_exact_rules_and_context() -> None:
    payload = prompt.build_messages("What is the ELSS lock-in?", [_chunk()])
    system = payload.messages[0]["content"]
    user = payload.messages[1]["content"]
    assert system.startswith(prompt.SYSTEM_RULES)
    assert "CONTEXT" in system
    assert "[chunk_id=hdfc_elss::lock_in::0 | fund=HDFC ELSS Tax Saver Fund Direct Plan Growth | section=lock_in]" in system
    assert "ELSS lock-in: 3 years." in system
    assert user == "What is the ELSS lock-in?"
    assert "http" not in system.lower()
    assert "http" not in user.lower()
    assert payload.context_tokens > 0


def test_prompt_strips_urls_from_context() -> None:
    payload = prompt.build_messages(
        "What is the lock-in?",
        [_chunk(text="See https://evil.example/x for details. Lock-in: 3 years.")],
    )
    assert "https://evil.example" not in payload.messages[0]["content"]
    assert "[link omitted]" in payload.messages[0]["content"]


def test_prompt_drops_lowest_scored_chunk_to_fit_budget() -> None:
    chunks = [
        _chunk(chunk_id=f"c{i}", text="word " * 200, score=1.0 - i * 0.1)
        for i in range(4)
    ]
    payload = prompt.build_messages("question", chunks, max_context_tokens=50)
    assert len(payload.chunks) == 1
    assert payload.chunks[0].chunk_id == "c0"


def test_prompt_feedback_is_included_for_regeneration() -> None:
    payload = prompt.build_messages("question", [_chunk()], feedback="advice")
    assert "failed validation: advice" in payload.messages[0]["content"]


def test_citation_uses_trusted_chunk_metadata() -> None:
    citation = answer.build_citation([], [_chunk()])
    assert citation is not None
    assert citation.url == "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth"
    assert citation.title == "HDFC ELSS Tax Saver Fund Direct Plan Growth"
    assert citation.section == "lock_in"
    assert citation.last_updated == "2026-12-03"


def test_citation_ignores_fake_url_in_model_text() -> None:
    # The model text is not an input to build_citation; only metadata is.
    citation = answer.build_citation(
        ["hdfc_elss::lock_in::0"],
        [_chunk(text="Visit https://fake.example for the answer.")],
    )
    assert citation is not None
    assert citation.url.startswith("https://groww.in/")


def test_citation_rejects_off_allowlist_metadata() -> None:
    chunk = _chunk(url="https://evil.example/fund")
    assert answer.build_citation([], [chunk]) is None


def test_citation_for_slug_reads_pages_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.config import settings

    processed = tmp_path / "processed"
    processed.mkdir()
    record = PageRecord(
        doc_id="hdfc_elss",
        url="https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        title="HDFC ELSS Tax Saver Fund Direct Plan Growth",
        fund_slug="hdfc_elss",
        fund_name="HDFC ELSS Tax Saver Fund Direct Plan Growth",
        role="elss",
        fetched_at="2026-12-03T09:00:00+05:30",
        nav_date="2026-12-02",
        content_hash="abc",
        sections=[],
    )
    path = processed / "pages.jsonl"
    path.write_text(json.dumps(record.model_dump(mode="json")) + "\n", encoding="utf-8")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    answer._read_pages.cache_clear()
    citation = answer.citation_for_slug("hdfc_elss")
    assert citation is not None
    assert citation.last_updated == "2026-12-03"
    assert citation.title == "HDFC ELSS Tax Saver Fund Direct Plan Growth"
    answer._read_pages.cache_clear()


def test_format_last_updated_converts_to_ist() -> None:
    assert answer.format_last_updated("2026-12-02T23:30:00+00:00") == "2026-12-03"
    assert answer.format_last_updated("2026-12-02") == "2026-12-02"
    assert answer.format_last_updated(None) == ""


@pytest.mark.parametrize(
    ("section", "text", "expected"),
    [
        (SectionName.expense_ratio, "Expense ratio: 1.18%.", "HDFC ELSS Tax Saver Fund Direct Plan Growth has an expense ratio of 1.18%."),
        (SectionName.exit_load, "Exit load: Nil.", "HDFC ELSS Tax Saver Fund Direct Plan Growth charges an exit load of Nil."),
        (SectionName.exit_load, "Exit load: 1% if redeemed within 1 year.", "HDFC ELSS Tax Saver Fund Direct Plan Growth charges an exit load of 1% if redeemed within 1 year."),
        (SectionName.min_investment, "Min. for SIP: ₹500", "The minimum SIP for HDFC ELSS Tax Saver Fund Direct Plan Growth is ₹500."),
        (SectionName.lock_in, "ELSS lock-in: 3 years.", "HDFC ELSS Tax Saver Fund Direct Plan Growth has a lock-in of 3 years."),
        (SectionName.risk, "Risk level: Very High Risk.", "HDFC ELSS Tax Saver Fund Direct Plan Growth is classified as Very High Risk."),
        (SectionName.benchmark, "Fund benchmark: NIFTY 500 Total Return Index.", "The benchmark for HDFC ELSS Tax Saver Fund Direct Plan Growth is NIFTY 500 Total Return Index."),
    ],
)
def test_extractive_answer_covers_six_core_fields(
    section: SectionName, text: str, expected: str
) -> None:
    assert answer.extractive_answer(_chunk(section=section, text=text)) == expected


def test_extractive_answer_returns_none_for_unknown_section() -> None:
    assert answer.extractive_answer(_chunk(section=SectionName.overview)) is None
    assert answer.extractive_answer(None) is None


def test_select_citation_chunk_prefers_requested_id() -> None:
    first = _chunk(chunk_id="a", score=0.9)
    second = _chunk(chunk_id="b", score=0.8)
    selected = answer.select_citation_chunk(["a"], [first, second], preferred_id="b")
    assert selected is not None
    assert selected.chunk_id == "b"
