"""P5a — fund resolution: aliases, fuzzy matching, anaphora, hints.

Resolution order is fixed: explicit hint → alias mention → fuzzy match →
session inheritance (only for anaphora) → none. Bare ``hdfc`` is intentionally
not an alias because it matches every page.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import yaml
from rapidfuzz import fuzz, process

from app.config import DISPLAY_NAMES, settings
from app.models.schemas import ResolvedFund

FUND_SLUGS = ("hdfc_large_cap", "hdfc_flexi_cap", "hdfc_elss", "hdfc_mid_cap", "hdfc_amc")
FUZZY_MIN = 85.0
FUZZY_AMBIGUITY_MARGIN = 3.0
HINT_FUZZY_MIN = 90.0

_EXTRA_ALIASES: dict[str, tuple[str, ...]] = {
    "hdfc_large_cap": (
        "hdfc large cap",
        "hdfc large cap fund",
        "large cap fund",
        "hdfc large cap fund direct growth",
    ),
    "hdfc_flexi_cap": (
        "hdfc flexi cap",
        "hdfc flexi cap fund",
        "flexi cap fund",
        "hdfc flexi cap fund direct plan growth",
        "hdfc equity fund",
    ),
    "hdfc_elss": (
        "hdfc elss",
        "hdfc elss tax saver",
        "elss tax saver fund",
        "hdfc elss tax saver fund direct plan growth",
        "tax saver fund",
    ),
    "hdfc_mid_cap": (
        "hdfc mid cap",
        "hdfc mid cap fund",
        "mid cap fund",
        "midcap fund",
        "mid cap opportunities",
        "hdfc mid cap fund direct growth",
    ),
    "hdfc_amc": (
        "hdfc amc",
        "hdfc mutual fund",
        "hdfc mf",
        "amc page",
        "fund house page",
    ),
}

_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|this fund|that fund|the fund|same fund|this scheme|that scheme)\b",
    re.IGNORECASE,
)
_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def normalize_text(text: str) -> str:
    """Lowercase, punctuation → spaces, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", _NORMALIZE_RE.sub(" ", text.lower())).strip()


def _alias_pattern(alias: str) -> re.Pattern[str]:
    words = [re.escape(word) for word in alias.split()]
    body = r"\s+".join(words)
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])")


@lru_cache(maxsize=4)
def _alias_table(path: str | None = None) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Return ``alias -> slug`` and ``slug -> all aliases`` (longest first)."""
    alias_map: dict[str, str] = {}
    by_slug: dict[str, set[str]] = {slug: set() for slug in FUND_SLUGS}

    for slug, display in DISPLAY_NAMES.items():
        normalized = normalize_text(display)
        if normalized:
            alias_map[normalized] = slug
            by_slug.setdefault(slug, set()).add(normalized)

    source = Path(path) if path is not None else settings.aliases_path
    if source.exists():
        payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        if isinstance(payload, dict):
            for slug, values in payload.items():
                if slug not in FUND_SLUGS or not isinstance(values, list):
                    continue
                for value in values:
                    normalized = normalize_text(str(value))
                    if normalized and normalized != "hdfc":
                        alias_map.setdefault(normalized, slug)
                        by_slug.setdefault(slug, set()).add(normalized)

    for slug, values in _EXTRA_ALIASES.items():
        for value in values:
            normalized = normalize_text(value)
            if normalized:
                alias_map.setdefault(normalized, slug)
                by_slug.setdefault(slug, set()).add(normalized)

    ordered = tuple(
        (alias, slug)
        for alias, slug in sorted(alias_map.items(), key=lambda item: (-len(item[0]), item[0]))
    )
    # Rebuild the map from ordered entries so duplicates are deterministic.
    alias_map = dict(ordered)
    slug_aliases = {
        slug: tuple(sorted(values, key=lambda value: (-len(value), value)))
        for slug, values in by_slug.items()
    }
    return alias_map, slug_aliases


def _patterns() -> tuple[tuple[re.Pattern[str], str], ...]:
    alias_map, _ = _alias_table()
    return tuple((_alias_pattern(alias), slug) for alias, slug in alias_map.items())


@lru_cache(maxsize=1)
def _compiled_patterns() -> tuple[tuple[re.Pattern[str], str], ...]:
    return _patterns()


def find_fund_mentions(text: str) -> list[str]:
    """Return unique slugs mentioned by alias, ordered by first appearance."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    hits: list[tuple[int, str]] = []
    for pattern, slug in _compiled_patterns():
        match = pattern.search(normalized)
        if match:
            hits.append((match.start(), slug))
    ordered: list[str] = []
    for _, slug in sorted(hits):
        if slug not in ordered:
            ordered.append(slug)
    return ordered


def _fuzzy_scores(text: str) -> dict[str, float]:
    _, slug_aliases = _alias_table()
    candidates: list[str] = []
    lookup: dict[str, str] = {}
    for slug, aliases in slug_aliases.items():
        for alias in aliases:
            candidates.append(alias)
            lookup[alias] = slug
    scores: dict[str, float] = {}
    for alias, score, _ in process.extract(
        text,
        candidates,
        scorer=fuzz.token_set_ratio,
        limit=len(candidates),
    ):
        slug = lookup[alias]
        scores[slug] = max(scores.get(slug, 0.0), float(score))
    return scores


def _fuzzy_resolve(text: str) -> ResolvedFund | None:
    scores = _fuzzy_scores(text)
    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_slug, best_score = ranked[0]
    if best_score < FUZZY_MIN:
        return None
    if len(ranked) > 1 and best_score - ranked[1][1] < FUZZY_AMBIGUITY_MARGIN:
        return ResolvedFund(
            slug=None,
            name=None,
            method="fuzzy",
            confidence=round(best_score / 100.0, 3),
            ambiguous=True,
        )
    return ResolvedFund(
        slug=best_slug,
        name=DISPLAY_NAMES.get(best_slug),
        method="fuzzy",
        confidence=round(best_score / 100.0, 3),
        ambiguous=False,
    )


def resolve_slug(value: str | None) -> str | None:
    """Map an explicit slug/alias to a known slug; never fuzzy-guess wildly."""
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = normalize_text(value)
    if normalized in FUND_SLUGS:
        return normalized
    alias_map, _ = _alias_table()
    if normalized in alias_map:
        return alias_map[normalized]
    scores = _fuzzy_scores(normalized)
    if not scores:
        return None
    slug, score = max(scores.items(), key=lambda item: (item[1], item[0]))
    return slug if score >= HINT_FUZZY_MIN else None


def resolve_fund(
    question: str,
    *,
    fund_hint: str | None = None,
    session_fund: str | None = None,
) -> ResolvedFund:
    """Resolve the fund for a question using the contract's fixed order."""
    normalized = normalize_text(question)

    hinted = resolve_slug(fund_hint)
    if hinted:
        return ResolvedFund(
            slug=hinted,
            name=DISPLAY_NAMES.get(hinted),
            method="hint",
            confidence=1.0,
            ambiguous=False,
        )

    mentions = find_fund_mentions(normalized)
    # A scheme mention outranks the generic AMC aliases ("amc", "fund house")
    # when the question also names a scheme, e.g. "fund house of HDFC ELSS".
    if "hdfc_amc" in mentions and any(slug != "hdfc_amc" for slug in mentions):
        mentions = [slug for slug in mentions if slug != "hdfc_amc"]
    if len(mentions) == 1:
        slug = mentions[0]
        return ResolvedFund(
            slug=slug,
            name=DISPLAY_NAMES.get(slug),
            method="alias",
            confidence=1.0,
            ambiguous=False,
        )
    if len(mentions) > 1:
        return ResolvedFund(
            slug=None,
            name=None,
            method="alias",
            confidence=1.0,
            ambiguous=True,
        )

    fuzzy = _fuzzy_resolve(normalized)
    if fuzzy is not None:
        return fuzzy

    if session_fund and session_fund in FUND_SLUGS and _ANAPHORA_RE.search(normalized):
        return ResolvedFund(
            slug=session_fund,
            name=DISPLAY_NAMES.get(session_fund),
            method="session",
            confidence=1.0,
            ambiguous=False,
        )

    return ResolvedFund(slug=None, name=None, method="none", confidence=0.0, ambiguous=False)


def all_aliases() -> dict[str, tuple[str, ...]]:
    """Expose the alias table for tests and docs."""
    _, by_slug = _alias_table()
    return by_slug


__all__ = [
    "FUZZY_MIN",
    "FUND_SLUGS",
    "all_aliases",
    "find_fund_mentions",
    "normalize_text",
    "resolve_fund",
    "resolve_slug",
]
