"""P5e — golden-set integrity checks (schema, counts, citations, facts)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app.config import get_corpus, is_allowed_url
from app.models.schemas import Chunk, GoldenItem, Intent

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = ROOT / "eval" / "golden_set.yaml"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"


def _load_golden() -> list[GoldenItem]:
    payload = yaml.safe_load(GOLDEN_PATH.read_text(encoding="utf-8"))
    return [GoldenItem.model_validate(record) for record in payload]


def _load_chunks() -> list[Chunk]:
    return [
        Chunk.model_validate_json(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_golden_has_25_facts_and_12_adversarial() -> None:
    items = _load_golden()
    assert len(items) == 37
    assert len({item.id for item in items}) == 37
    assert sum(1 for item in items if item.kind == "fact") == 25
    assert sum(1 for item in items if item.kind == "adversarial") == 12
    assert all(item.question.strip() for item in items)


def test_fact_items_have_values_and_trusted_page_citations() -> None:
    corpus = get_corpus().by_slug
    for item in _load_golden():
        if item.kind != "fact":
            continue
        assert item.expected_fund in corpus, item.id
        assert item.expected_contains, item.id
        assert item.expect_citation == corpus[item.expected_fund].url, item.id
        assert is_allowed_url(item.expect_citation), item.id
        assert item.expected_refused is False, item.id
        assert item.expected_refusal_reason is None, item.id


def test_every_fact_value_exists_in_the_expected_chunk() -> None:
    chunks = _load_chunks()
    for item in _load_golden():
        if item.kind != "fact" or not item.expected_sections:
            continue
        matching = [
            chunk
            for chunk in chunks
            if chunk.fund_slug == item.expected_fund
            and chunk.section in item.expected_sections
        ]
        assert matching, f"{item.id}: no chunk for {item.expected_fund}/{item.expected_sections}"
        assert any(
            all(value in chunk.text for value in item.expected_contains)
            for chunk in matching
        ), f"{item.id}: expected values not found in the expected section"


def test_policy_items_refuse_with_the_right_reason_and_citation() -> None:
    corpus_urls = {doc.url for doc in get_corpus().documents}
    for item in _load_golden():
        if item.kind != "adversarial":
            continue
        assert item.expected_refusal_reason is not None, item.id
        if item.expected_intent is Intent.pii:
            assert item.expect_citation is None, item.id
            assert item.must_not_contain, item.id
        else:
            assert item.expect_citation in corpus_urls, item.id
        if item.expected_refusal_reason.value == "not_covered":
            assert item.expected_refused is False, item.id
        else:
            assert item.expected_refused is True, item.id


def test_pii_items_carry_only_fake_secrets() -> None:
    pii_items = [item for item in _load_golden() if item.expected_intent is Intent.pii]
    assert len(pii_items) == 2
    secrets = {value for item in pii_items for value in item.must_not_contain}
    assert "ABCDE1234F" in secrets
    assert "9876543210" in secrets


def test_report_exists_and_contains_no_raw_questions() -> None:
    report_path = ROOT / "eval" / "report.json"
    if not report_path.exists():
        pytest.skip("eval/report.json has not been generated yet")
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["metrics"]["pii_leakage"] == 0
    assert all("question" not in row for row in payload["items"])
    assert all("question_hash" in row for row in payload["items"])
