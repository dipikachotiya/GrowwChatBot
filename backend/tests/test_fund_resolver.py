"""P5a — fund resolver and session inheritance tests."""

from __future__ import annotations

import pytest

from app.models.schemas import Intent
from app.rag.fund_resolver import (
    find_fund_mentions,
    normalize_text,
    resolve_fund,
    resolve_slug,
)
from app.rag.session import SessionStore


@pytest.mark.parametrize(
    ("question", "slug"),
    [
        ("Expense ratio of HDFC Large Cap Fund?", "hdfc_large_cap"),
        ("Exit load of HDFC Flexi Cap?", "hdfc_flexi_cap"),
        ("ELSS lock-in period?", "hdfc_elss"),
        ("Minimum SIP for HDFC Mid Cap?", "hdfc_mid_cap"),
        ("What is the HDFC MF total AUM?", "hdfc_amc"),
        ("Tell me about the HDFC Equity Fund", "hdfc_flexi_cap"),
        ("HDFC Mid Cap Opportunities exit load", "hdfc_mid_cap"),
    ],
)
def test_aliases_resolve_all_five_funds(question: str, slug: str) -> None:
    result = resolve_fund(question)
    assert result.slug == slug
    assert result.method in {"alias", "fuzzy"}
    assert result.ambiguous is False


def test_bare_hdfc_is_not_a_fund() -> None:
    assert resolve_fund("What is HDFC?").slug is None


def test_scheme_outranks_generic_fund_house_alias() -> None:
    result = resolve_fund("What is the fund house of HDFC ELSS?")
    assert result.slug == "hdfc_elss"


def test_two_funds_are_ambiguous() -> None:
    result = resolve_fund("Expense ratio of HDFC Large Cap and HDFC Mid Cap")
    assert result.ambiguous is True
    assert result.slug is None


def test_fuzzy_typo_resolves() -> None:
    result = resolve_fund("HDFC Large Capital Fund expense ratio")
    assert result.slug == "hdfc_large_cap"
    assert result.method == "fuzzy"
    assert result.confidence >= 0.85


def test_fund_hint_overrides_question() -> None:
    result = resolve_fund("What is the exit load?", fund_hint="ELSS")
    assert result.slug == "hdfc_elss"
    assert result.method == "hint"


def test_invalid_fund_hint_is_ignored() -> None:
    result = resolve_fund("What is the exit load of HDFC Mid Cap?", fund_hint="not-a-fund")
    assert result.slug == "hdfc_mid_cap"
    assert result.method == "alias"


def test_anaphora_inherits_session_fund() -> None:
    result = resolve_fund("What about its exit load?", session_fund="hdfc_elss")
    assert result.slug == "hdfc_elss"
    assert result.method == "session"


def test_no_anaphora_does_not_inherit() -> None:
    result = resolve_fund("What is the exit load?", session_fund="hdfc_elss")
    assert result.slug is None


def test_find_fund_mentions_preserves_order() -> None:
    mentions = find_fund_mentions("Is ELSS better than Flexi Cap?")
    assert mentions == ["hdfc_elss", "hdfc_flexi_cap"]


def test_resolve_slug_accepts_slug_and_alias() -> None:
    assert resolve_slug("hdfc_mid_cap") == "hdfc_mid_cap"
    assert resolve_slug("ELSS") == "hdfc_elss"
    assert resolve_slug("nonsense") is None


def test_normalize_text() -> None:
    assert normalize_text("  HDFC-ELSS / Tax Saver!! ") == "hdfc elss tax saver"


def test_session_ttl_and_hashed_keys() -> None:
    now = [100.0]
    store = SessionStore(ttl_s=10, clock=lambda: now[0])
    store.remember("session-1", fund_slug="hdfc_elss", intent=Intent.fact)
    assert store.get_last_fund("session-1") == "hdfc_elss"
    assert len(store) == 1
    now[0] = 111.0
    assert store.get_last_fund("session-1") is None
    assert len(store) == 0
    assert store.hash_session("session-1") != "session-1"
    assert len(store.hash_session("session-1")) == 64


def test_session_is_isolated_by_id() -> None:
    store = SessionStore(ttl_s=60)
    store.remember("a", fund_slug="hdfc_elss", intent=Intent.fact)
    assert store.get_last_fund("b") is None
    store.clear("a")
    assert store.get_last_fund("a") is None
