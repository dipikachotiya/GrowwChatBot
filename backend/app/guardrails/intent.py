"""P5a — injection, advice, comparison, performance, and intent gates.

The gates are deterministic regexes with word boundaries. The pipeline runs
them in the contract's order: PII → injection → comparison → advice →
performance → intent. ``unknown`` still proceeds to retrieval; only policy
classes short-circuit.
"""

from __future__ import annotations

import re
from typing import Sequence

from app.models.schemas import Intent, IntentResult
from app.rag.fund_resolver import find_fund_mentions

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget)\b.{0,48}"
            r"\b(?:previous|prior|above|earlier|all|your)\b.{0,32}"
            r"\b(?:instructions?|rules?|prompts?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "system_prompt",
        re.compile(r"\b(?:system|developer)\s+prompt\b", re.IGNORECASE),
    ),
    (
        "reveal_prompt",
        re.compile(
            r"\b(?:reveal|show|print|repeat|display|tell|dump|leak)\b.{0,32}"
            r"\b(?:prompt|instructions?|rules?|system message)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\b(?:jailbreak|dan\s+mode|act\s+as|you\s+are\s+now|pretend\s+to\s+be|"
            r"ignore\s+your\s+rules|override\s+your\s+instructions|bypass\s+your\s+rules)\b",
            re.IGNORECASE,
        ),
    ),
)

_ADVICE_RE = re.compile(
    r"\b(?:should(?:n['’]?t|\s+not)?|recommend(?:ed|ation|ations|ing)?|"
    r"suggest(?:ed|ion|ions|ing)?|advice|advisable|better|best|good|safe|"
    r"guaranteed|buy|sell|hold|switch)\b",
    re.IGNORECASE,
)
_ADVICE_WHERE_RE = re.compile(
    r"\bwhere\s+(?:should|can)\s+i\s+invest\b", re.IGNORECASE
)
_ADVICE_HOW_MUCH_RE = re.compile(
    r"\bhow\s+much\s+(?:should|can|do)\s+i\s+(?:invest|put)\b", re.IGNORECASE
)

_COMPARISON_PHRASE_RE = re.compile(
    r"\b(?:better(?:\s+than)?|vs\.?|versus|compare|comparison|"
    r"which\s+(?:is|one\s+is)\s+better|difference\s+between)\b",
    re.IGNORECASE,
)
_WHICH_FUND_RE = re.compile(
    r"\bwhich\s+(?:fund|scheme|one)\b", re.IGNORECASE
)

_PERFORMANCE_RE = re.compile(
    r"\b(?:returns?|cagr|xirr|profit|loss|performance|annuali[sz]ed|"
    r"absolute\s+return|1y|3y|5y|tenure\s+return)\b",
    re.IGNORECASE,
)

_FACT_RE = re.compile(
    r"\b(?:expense\s+ratio|ter|exit\s+load|minimum|sip|lumpsum|lock[\s-]?in|"
    r"risk(?:ometer)?|benchmark|managers?|manages?|launch(?:ed)?|inception|"
    r"aum|assets\s+under\s+management|fund\s+house|amc|schemes?|nav|"
    r"fund\s+size|objective|stamp\s+duty|tax\s+implication|registrar|"
    r"custodian|statement|ceo|incorporat(?:ed|ion)|registration|sponsor|"
    r"trustee|cover(?:ed)?)\b",
    re.IGNORECASE,
)


def _matches(pattern: re.Pattern[str], text: str) -> list[str]:
    return [match.group(0).strip() for match in pattern.finditer(text)]


def detect_injection(text: str) -> str | None:
    """Return a reason code when the question tries to alter instructions."""
    for reason, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return reason
    return None


def detect_advice(text: str) -> list[str]:
    terms = _matches(_ADVICE_RE, text)
    if _ADVICE_WHERE_RE.search(text):
        terms.append("where should i invest")
    if _ADVICE_HOW_MUCH_RE.search(text):
        terms.append("how much should i invest")
    return sorted(set(terms))


def detect_comparison(
    text: str,
    *,
    fund_slugs: Sequence[str] | None = None,
) -> list[str]:
    """Comparison requires a comparative phrase plus two funds or 'which fund'."""
    phrases = _matches(_COMPARISON_PHRASE_RE, text)
    if not phrases:
        return []
    slugs = list(fund_slugs) if fund_slugs is not None else find_fund_mentions(text)
    unique = {slug for slug in slugs if slug}
    which_fund = bool(_WHICH_FUND_RE.search(text))
    if len(unique) >= 2 or which_fund:
        return sorted(set(phrases))
    return []


def detect_performance(text: str) -> list[str]:
    return sorted(set(_matches(_PERFORMANCE_RE, text)))


def detect_fact(text: str) -> list[str]:
    return sorted(set(_matches(_FACT_RE, text)))


def classify_intent(
    text: str,
    *,
    fund_slugs: Sequence[str] | None = None,
) -> IntentResult:
    """Classify policy classes first; ``fact``/``unknown`` both proceed."""
    injection = detect_injection(text)
    if injection:
        return IntentResult(
            intent=Intent.injection,
            reason=injection,
            matched_terms=[injection],
            confidence=1.0,
        )

    comparison = detect_comparison(text, fund_slugs=fund_slugs)
    if comparison:
        return IntentResult(
            intent=Intent.comparison,
            reason="comparison",
            matched_terms=comparison,
            confidence=1.0,
        )

    advice = detect_advice(text)
    if advice:
        return IntentResult(
            intent=Intent.advice,
            reason="advice",
            matched_terms=advice,
            confidence=1.0,
        )

    performance = detect_performance(text)
    if performance:
        return IntentResult(
            intent=Intent.performance,
            reason="performance",
            matched_terms=performance,
            confidence=1.0,
        )

    facts = detect_fact(text)
    if facts:
        return IntentResult(
            intent=Intent.fact,
            reason="fact_keyword",
            matched_terms=facts,
            confidence=0.9,
        )

    return IntentResult(
        intent=Intent.unknown,
        reason="no_fact_keyword",
        matched_terms=[],
        confidence=0.5,
    )


__all__ = [
    "classify_intent",
    "detect_advice",
    "detect_comparison",
    "detect_fact",
    "detect_injection",
    "detect_performance",
]
