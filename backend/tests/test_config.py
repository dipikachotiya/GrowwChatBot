"""The corpus allowlist is code, not prompt text."""

from __future__ import annotations

import copy

import pytest

from app.config import (
    ALLOWED_ROLES,
    get_corpus,
    is_allowed_url,
    normalize_path,
    settings,
    validate_corpus,
)
from app.errors import AllowlistError, ConfigurationError


def _payload() -> dict:
    corpus = get_corpus()
    return {
        "amc": corpus.amc,
        "documents": [doc.model_dump() for doc in corpus.documents],
    }


def test_corpus_has_exactly_five_documents_with_all_roles() -> None:
    corpus = get_corpus()
    assert len(corpus.documents) == 5
    assert {doc.role for doc in corpus.documents} == ALLOWED_ROLES
    assert len(corpus.allowed_paths) == 5
    assert all(doc.url.startswith("https://groww.in/mutual-funds/") for doc in corpus.documents)


def test_sixth_document_is_rejected() -> None:
    payload = copy.deepcopy(_payload())
    payload["documents"].append(
        {
            "doc_id": "hdfc_extra",
            "role": "extra",
            "url": "https://groww.in/mutual-funds/hdfc-extra-fund-direct-growth",
        }
    )
    with pytest.raises(AllowlistError, match="exactly 5"):
        validate_corpus(payload)


def test_non_groww_host_is_rejected() -> None:
    payload = copy.deepcopy(_payload())
    payload["documents"][0]["url"] = (
        "https://example.com/mutual-funds/amc/hdfc-mutual-funds"
    )
    with pytest.raises(AllowlistError, match="host"):
        validate_corpus(payload)


def test_duplicate_role_is_rejected() -> None:
    payload = copy.deepcopy(_payload())
    payload["documents"][1]["role"] = "amc"
    with pytest.raises(ConfigurationError, match="Duplicate role"):
        validate_corpus(payload)


def test_query_strings_are_rejected() -> None:
    payload = copy.deepcopy(_payload())
    payload["documents"][0]["url"] += "?ref=evil"
    with pytest.raises(AllowlistError, match="query strings"):
        validate_corpus(payload)


def test_allowed_urls_are_exact() -> None:
    corpus = get_corpus()
    for doc in corpus.documents:
        assert is_allowed_url(doc.url)
        assert is_allowed_url(doc.url + "/")

    assert not is_allowed_url(
        "https://groww.in/mutual-funds/sbi-small-cap-fund-direct-growth"
    )
    assert not is_allowed_url(
        "https://example.com/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth"
    )
    assert not is_allowed_url(
        "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth?x=1"
    )
    assert not is_allowed_url("javascript:alert(1)")


def test_normalize_path() -> None:
    assert normalize_path("/mutual-funds/hdfc-elss/") == "/mutual-funds/hdfc-elss"
    assert normalize_path("/a//b/../c/") == "/a/c"
    assert normalize_path("") == "/"


def test_relative_paths_resolve_against_repo_root() -> None:
    assert settings.data_dir.is_absolute()
    assert settings.chroma_path.is_absolute()
    assert settings.model_cache_dir.is_absolute()
    assert settings.data_dir.name == "data"
    assert settings.chroma_path.name == "chroma"


def test_corpus_is_cached() -> None:
    assert get_corpus() is get_corpus()
