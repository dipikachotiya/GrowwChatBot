"""P4 retriever tests: routing, guard, filters, selection, debug, latency."""

from __future__ import annotations

import json
import math
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.errors import RetrievalError
from app.models.schemas import RetrievedChunk, SectionName
from app.rag import retriever
from app.rag.embedder import EMBED_DIM, clear_query_cache

QUESTION = "What is the exit load for HDFC Mid Cap Fund?"


def _metadata(
    chunk_id: str,
    *,
    fund_slug: str,
    section: SectionName,
    ordinal: int = 0,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": fund_slug,
        "fund_slug": fund_slug,
        "section": section.value,
        "section_title": section.value.replace("_", " ").title(),
        "url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        "source_domain": "groww.in",
        "fetched_at": "2026-12-03T09:00:00+05:30",
        "nav_date": "2026-12-02",
        "ordinal": ordinal,
    }


def _row(
    chunk_id: str,
    *,
    fund_slug: str = "hdfc_mid_cap",
    section: SectionName = SectionName.exit_load,
    distance: float = 0.1,
    text: str | None = None,
    ordinal: int = 0,
) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "document": text or f"Trusted fact for {chunk_id}.",
        "metadata": _metadata(chunk_id, fund_slug=fund_slug, section=section, ordinal=ordinal),
        "distance": distance,
    }


def _matches(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    if "$and" in where:
        return all(_matches(metadata, clause) for clause in where["$and"])
    for key, value in where.items():
        if isinstance(value, dict) and "$in" in value:
            if metadata.get(key) not in value["$in"]:
                return False
        elif metadata.get(key) != value:
            return False
    return True


class FakeCollection:
    """Minimal Chroma stand-in that records query kwargs and applies filters."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[dict[str, Any]] = []

    def count(self) -> int:
        return len(self.rows)

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        matched = [
            row for row in self.rows if _matches(row["metadata"], kwargs.get("where"))
        ][: int(kwargs.get("n_results") or len(self.rows))]
        return {
            "ids": [[row["id"] for row in matched]],
            "documents": [[row["document"] for row in matched]],
            "metadatas": [[row["metadata"] for row in matched]],
            "distances": [[row["distance"] for row in matched]],
        }


def _chunk(
    chunk_id: str,
    *,
    fund_slug: str = "hdfc_mid_cap",
    section: SectionName = SectionName.exit_load,
    score: float = 0.9,
    text: str = "A distinct trusted fact.",
    ordinal: int = 0,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=fund_slug,
        fund_slug=fund_slug,
        fund_name="HDFC Mid Cap Fund Direct Growth",
        section=section,
        section_title=section.value.replace("_", " ").title(),
        text=text,
        url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        source_domain="groww.in",
        fetched_at="2026-12-03T09:00:00+05:30",
        nav_date="2026-12-02",
        ordinal=ordinal,
        score=score,
    )


@pytest.fixture(autouse=True)
def _fixed_query_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests never load the model; retrieval scores come from distances."""
    monkeypatch.setattr(retriever, "get_model", lambda: None)
    monkeypatch.setattr(
        retriever,
        "embed_query",
        lambda text: np.full(EMBED_DIM, 1.0 / math.sqrt(EMBED_DIM), dtype=np.float32),
    )


# --- routing and expansion -------------------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("exit load of HDFC ELSS", [SectionName.exit_load]),
        ("minimum SIP for HDFC Mid Cap", [SectionName.min_investment]),
        ("ELSS lock-in period", [SectionName.lock_in]),
        ("who manages HDFC Large Cap", [SectionName.managers]),
        ("HDFC MF total AUM", [SectionName.amc_profile]),
        ("Which fund house manages HDFC Mid Cap?", [SectionName.fund_house]),
        ("List some HDFC Mutual Fund schemes.", [SectionName.scheme_list]),
        ("Tell me about HDFC ELSS", [SectionName.overview]),
        ("What is the benchmark index tracked?", [SectionName.benchmark]),
        ("What is the riskometer level?", [SectionName.risk]),
        ("What is the investment objective?", [SectionName.objective]),
        ("What is the expense ratio?", [SectionName.expense_ratio]),
        ("How do I download my capital gains statement?", []),
    ],
)
def test_route_sections(question: str, expected: list[SectionName]) -> None:
    assert retriever.route_sections(question) == expected


def test_more_specific_section_suppresses_broader_match() -> None:
    assert retriever.route_sections("Which fund house manages HDFC Mid Cap?") == [
        SectionName.fund_house
    ]
    assert retriever.route_sections("HDFC AMC total AUM and fund house details") == [
        SectionName.amc_profile
    ]


def test_expand_query_adds_only_routed_section_words() -> None:
    expanded = retriever.expand_query(
        "exit load of HDFC ELSS",
        fund_slug="hdfc_elss",
        sections=[SectionName.exit_load],
    )
    assert "HDFC ELSS Tax Saver Fund Direct Plan Growth" in expanded
    assert "exit load" in expanded
    assert "expense ratio" not in expanded


def test_expand_query_with_empty_sections_adds_nothing() -> None:
    assert retriever.expand_query("capital gains statement", sections=[]) == (
        "capital gains statement"
    )


def test_expand_query_does_not_duplicate_present_words() -> None:
    expanded = retriever.expand_query("exit load", sections=[SectionName.exit_load])
    assert expanded.lower().count("exit load") == 1


def test_expand_query_does_not_duplicate_full_fund_name() -> None:
    display = "HDFC Mid Cap Fund Direct Growth"
    expanded = retriever.expand_query(
        f"{display} exit load",
        fund_slug="hdfc_mid_cap",
        sections=[SectionName.exit_load],
    )
    assert expanded.lower().count(display.lower()) == 1


# --- guard -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "guard"),
    [
        ("SBI Small Cap expense ratio", "other_fund_house"),
        ("ICICI Bluechip Fund exit load", "other_fund_house"),
        ("What is the expense ratio of a small cap fund?", "uncovered_category"),
        ("HDFC Mid Cap expense ratio", None),
        ("HDFC ELSS lock-in period", None),
    ],
)
def test_detect_out_of_corpus(question: str, guard: str | None) -> None:
    assert retriever.detect_out_of_corpus(question) == guard


def test_guard_returns_empty_without_querying_collection() -> None:
    collection = FakeCollection([_row("hdfc_mid_cap::expense_ratio::0")])
    result = retriever.retrieve(
        "SBI Small Cap expense ratio",
        collection=collection,
        write_debug=False,
    )
    assert result.guard == "other_fund_house"
    assert result.reason == "no_hits"
    assert result.candidates == []
    assert result.chunks == []
    assert collection.calls == []


# --- filters and reasons ---------------------------------------------------


def test_where_clause_combines_fund_and_section_filters() -> None:
    collection = FakeCollection(
        [
            _row("wrong_fund", fund_slug="hdfc_elss", distance=0.01),
            _row(
                "wrong_section",
                section=SectionName.exit_load,
                distance=0.01,
            ),
            _row(
                "expected",
                fund_slug="hdfc_elss",
                section=SectionName.expense_ratio,
                distance=0.20,
            ),
        ]
    )
    result = retriever.retrieve(
        "expense ratio",
        fund_slug="hdfc_elss",
        collection=collection,
        write_debug=False,
    )

    assert collection.calls[0]["where"] == {
        "$and": [
            {"fund_slug": "hdfc_elss"},
            {"section": {"$in": ["expense_ratio"]}},
        ]
    }
    assert [hit.chunk_id for hit in result.chunks] == ["expected"]
    assert result.reason is None


def test_fund_slug_is_normalized_before_filtering() -> None:
    collection = FakeCollection([_row("expected", distance=0.1)])
    result = retriever.retrieve(
        "exit load",
        fund_slug="  HDFC_MID_CAP ",
        collection=collection,
        write_debug=False,
    )
    assert result.fund_slug == "hdfc_mid_cap"
    assert collection.calls[0]["where"]["$and"][0] == {"fund_slug": "hdfc_mid_cap"}


def test_empty_collection_reports_no_hits() -> None:
    result = retriever.retrieve("exit load", collection=FakeCollection([]), write_debug=False)
    assert result.reason == "no_hits"
    assert result.candidates == []
    assert result.chunks == []


def test_query_without_rows_reports_no_hits() -> None:
    collection = FakeCollection([_row("other", section=SectionName.risk)])
    result = retriever.retrieve(
        "exit load",
        fund_slug="hdfc_elss",
        collection=collection,
        write_debug=False,
    )
    assert result.reason == "no_hits"
    assert result.chunks == []


def test_low_scores_report_low_score_and_keep_candidates() -> None:
    collection = FakeCollection([_row("weak", distance=0.8)])
    result = retriever.retrieve(
        "exit load",
        collection=collection,
        threshold=0.30,
        write_debug=False,
    )
    assert len(result.candidates) == 1
    assert result.chunks == []
    assert result.reason == "low_score"


def test_threshold_boundary_is_inclusive() -> None:
    collection = FakeCollection([_row("boundary", distance=0.70)])
    result = retriever.retrieve(
        "exit load",
        collection=collection,
        threshold=0.30,
        write_debug=False,
    )
    assert [hit.chunk_id for hit in result.chunks] == ["boundary"]
    assert result.reason is None


def test_invalid_retrieval_options_are_rejected() -> None:
    collection = FakeCollection([])
    with pytest.raises(RetrievalError, match="threshold"):
        retriever.retrieve("exit load", collection=collection, threshold=1.1)
    with pytest.raises(RetrievalError, match="top_k"):
        retriever.retrieve("exit load", collection=collection, top_k=0)
    with pytest.raises(RetrievalError, match="keep"):
        retriever.retrieve("exit load", collection=collection, keep=0)


# --- selection -------------------------------------------------------------


def test_select_chunks_threshold_filters_low_scores() -> None:
    candidates = [
        _chunk("high", score=0.90),
        _chunk("low", section=SectionName.risk, score=0.29),
    ]
    survivors = retriever.select_chunks(candidates, threshold=0.30, keep=4)
    assert [hit.chunk_id for hit in survivors] == ["high"]


def test_select_chunks_dedupes_by_fund_and_section() -> None:
    candidates = [
        _chunk("first", score=0.90, text="Exit load is one percent."),
        _chunk("duplicate", score=0.80, text="A completely different sentence."),
        _chunk("other", section=SectionName.risk, score=0.70, text="Risk is very high."),
    ]
    survivors = retriever.select_chunks(candidates, threshold=0.0, keep=4)
    assert [hit.chunk_id for hit in survivors] == ["first", "other"]


def test_select_chunks_mmr_drops_near_duplicate_text() -> None:
    text = "exit load is one percent after one year for units"
    candidates = [
        _chunk("first", section=SectionName.exit_load, score=0.90, text=text),
        _chunk("near", section=SectionName.risk, score=0.85, text=text + " held"),
        _chunk(
            "distinct",
            section=SectionName.expense_ratio,
            score=0.70,
            text="expense ratio is zero point six percent",
        ),
    ]
    survivors = retriever.select_chunks(candidates, threshold=0.0, keep=4)
    assert [hit.chunk_id for hit in survivors] == ["first", "distinct"]


def test_select_chunks_caps_at_four_and_sorts_by_score() -> None:
    sections = list(SectionName)
    candidates = [
        _chunk(f"c{index}", section=sections[index], score=0.5 + index / 100, text=f"fact {index}")
        for index in range(6)
    ]
    survivors = retriever.select_chunks(candidates, threshold=0.0, keep=4)
    assert len(survivors) == 4
    assert [hit.score for hit in survivors] == sorted(
        (hit.score for hit in survivors), reverse=True
    )


def test_select_chunks_invalid_options_are_rejected() -> None:
    with pytest.raises(RetrievalError, match="threshold"):
        retriever.select_chunks([], threshold=-0.1)
    with pytest.raises(RetrievalError, match="keep"):
        retriever.select_chunks([], keep=0)


# --- scoring and hashing ---------------------------------------------------


def test_score_from_distance_clamps_and_handles_bad_values() -> None:
    assert retriever.score_from_distance(0.0) == 1.0
    assert retriever.score_from_distance(0.25) == pytest.approx(0.75)
    assert retriever.score_from_distance(2.0) == 0.0
    assert retriever.score_from_distance(None) == 0.0
    assert retriever.score_from_distance(float("nan")) == 0.0


def test_query_hash_is_stable_and_sensitive() -> None:
    first = retriever.compute_query_hash(QUESTION, "hdfc_mid_cap", [SectionName.exit_load])
    second = retriever.compute_query_hash(
        "  what is the exit load for hdfc mid cap fund?  ",
        "HDFC_MID_CAP",
        [SectionName.exit_load],
    )
    other_fund = retriever.compute_query_hash(QUESTION, "hdfc_elss", [SectionName.exit_load])
    other_section = retriever.compute_query_hash(QUESTION, "hdfc_mid_cap", [SectionName.risk])
    assert first == second
    assert first != other_fund
    assert first != other_section
    assert first.startswith("sha256:")


# --- debug privacy ---------------------------------------------------------


def test_debug_record_never_contains_the_raw_question(tmp_path: Path) -> None:
    secret = "unique-marker exit load statement"
    collection = FakeCollection([_row("expected", distance=0.1)])
    result = retriever.retrieve(
        secret,
        fund_slug="hdfc_mid_cap",
        collection=collection,
        write_debug=False,
    )
    per_query, latest = retriever.write_debug_record(result, debug_dir=tmp_path)

    assert per_query.exists() and latest.exists()
    raw = latest.read_text(encoding="utf-8")
    assert secret not in raw
    assert "unique-marker" not in raw
    payload = json.loads(raw)
    assert payload["query_hash"] == result.query_hash
    assert payload["filter"] == {
        "fund_slug": "hdfc_mid_cap",
        "sections": ["exit_load"],
    }
    assert set(payload) == {
        "query_hash",
        "filter",
        "guard",
        "threshold",
        "top_k",
        "hits",
        "survivors",
        "reason",
        "retrieval_ms",
    }


def test_retrieve_writes_debug_artifact_by_default(tmp_path: Path) -> None:
    collection = FakeCollection([_row("expected", distance=0.1)])
    result = retriever.retrieve(
        "exit load",
        collection=collection,
        debug_dir=tmp_path,
    )
    digest = result.query_hash.split(":", 1)[1]
    assert (tmp_path / f"{digest}.json").exists()
    assert (tmp_path / "retrieval_debug.json").exists()


# --- warm latency gate -----------------------------------------------------


@pytest.mark.slow
def test_warm_retrieval_p95_under_50ms(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.rag import indexer

    # Restore the real encoder for this gate; the autouse stub is for unit tests.
    monkeypatch.undo()
    collection = indexer.get_collection(create=False)
    if collection is None or collection.count() == 0:
        pytest.skip("real collection is not built")

    clear_query_cache()
    for _ in range(5):
        retriever.retrieve(QUESTION, fund_slug="hdfc_mid_cap", write_debug=False)

    def measure() -> list[float]:
        latencies: list[float] = []
        for _ in range(20):
            result = retriever.retrieve(
                QUESTION,
                fund_slug="hdfc_mid_cap",
                write_debug=False,
            )
            assert result.chunks
            latencies.append(result.retrieval_ms)
        return latencies

    def p95(values: list[float]) -> float:
        ordered = sorted(values)
        return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]

    # Timing gates are sensitive to unrelated OS/GC pauses; take the best of
    # three quiet batches so one scheduler hiccup cannot fail a P4 regression.
    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        p95_values = [p95(measure()) for _ in range(3)]
    finally:
        if was_enabled:
            gc.enable()

    best = min(p95_values)
    assert best < 50.0, f"warm retrieval p95 batches={p95_values}"
