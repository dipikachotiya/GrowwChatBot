"""P5c — deterministic answer validation.

Checks run in a fixed order: empty → PII echo → length → advice → performance →
number grounding → citation. Length and citation are repaired in place; advice
and grounding trigger one regeneration; performance deflects; PII echo becomes
the privacy template.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Sequence

from app.config import settings
from app.guardrails.pii import detect_pii
from app.models.schemas import RetrievedChunk, ValidationResult

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PERCENT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*%")
_ADVICE_RE = re.compile(
    r"\b(?:should(?:n['’]?t|\s+not)?|recommend(?:ed|ation|ations|ing)?|"
    r"suggest(?:ed|ion|ions|ing)?|better|best|good|safe|guaranteed|buy|sell|hold)\b",
    re.IGNORECASE,
)
_PERFORMANCE_RE = re.compile(
    r"\b(?:returns?|cagr|xirr|profit|loss|performance|annuali[sz]ed|"
    r"absolute\s+return|1y|3y|5y|tenure\s+return)\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split on .!? followed by whitespace; decimals and ₹ amounts survive."""
    if not isinstance(text, str):
        return []
    stripped = text.strip()
    if not stripped:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(stripped) if part.strip()]


def truncate_sentences(text: str, max_sentences: int | None = None) -> str:
    limit = settings.max_answer_sentences if max_sentences is None else max_sentences
    sentences = split_sentences(text)
    if len(sentences) <= limit:
        return text.strip()
    return " ".join(sentences[:limit]).strip()


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value.replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def extract_numbers(text: str) -> set[Decimal]:
    numbers: set[Decimal] = set()
    for match in _NUMBER_RE.finditer(text):
        value = _decimal(match.group(0))
        if value is not None:
            numbers.add(value)
    return numbers


def _context_text(chunks: Sequence[RetrievedChunk]) -> str:
    return "\n".join(chunk.text for chunk in chunks)


def _citation_selection(
    used_chunk_ids: Sequence[str],
    chunks: Sequence[RetrievedChunk],
) -> tuple[list[str], str | None, bool]:
    if not chunks:
        return [], None, False
    context_ids = {chunk.chunk_id for chunk in chunks}
    valid: list[str] = []
    invalid = False
    for chunk_id in used_chunk_ids:
        if chunk_id in context_ids and chunk_id not in valid:
            valid.append(chunk_id)
        elif chunk_id not in context_ids:
            invalid = True
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if valid:
        preferred = max(valid, key=lambda chunk_id: (by_id[chunk_id].score, chunk_id))
    else:
        preferred = max(chunks, key=lambda chunk: (chunk.score, chunk.chunk_id)).chunk_id
        valid = [preferred]
    return valid, preferred, invalid


def validate_answer(
    answer: str,
    *,
    answered: bool = True,
    used_chunk_ids: Sequence[str] = (),
    chunks: Sequence[RetrievedChunk] = (),
    max_sentences: int | None = None,
) -> ValidationResult:
    """Validate and repair one generated answer."""
    if not answered or not isinstance(answer, str) or not answer.strip():
        return ValidationResult(
            ok=False,
            failures=["empty"],
            action="not_covered",
            answer="",
            used_chunk_ids=[],
            citation_chunk_id=None,
        )

    if not chunks:
        return ValidationResult(
            ok=False,
            failures=["citation"],
            action="not_covered",
            answer=answer.strip(),
            used_chunk_ids=[],
            citation_chunk_id=None,
        )

    failures: list[str] = []
    redacted = False

    pii = detect_pii(answer)
    if pii.found:
        return ValidationResult(
            ok=False,
            failures=["pii_echo"],
            action="privacy_template",
            answer=pii.redacted,
            used_chunk_ids=[],
            citation_chunk_id=None,
            redacted=True,
        )

    sanitized = truncate_sentences(answer, max_sentences)
    if sanitized != answer.strip():
        failures.append("length")

    advice = sorted({match.group(0).lower() for match in _ADVICE_RE.finditer(sanitized)})
    if advice:
        failures.append("advice")

    context = _context_text(chunks)
    context_numbers = extract_numbers(context)
    context_lower = context.lower()

    performance_terms = sorted(
        {match.group(0).lower() for match in _PERFORMANCE_RE.finditer(sanitized)}
    )
    ungrounded_terms = [term for term in performance_terms if term not in context_lower]
    percent_values = [
        _decimal(match.group(1)) for match in _PERCENT_RE.finditer(sanitized)
    ]
    ungrounded_percent = any(
        value is not None and value not in context_numbers for value in percent_values
    )
    if ungrounded_terms or ungrounded_percent:
        failures.append("performance")

    answer_numbers = extract_numbers(sanitized)
    if any(value not in context_numbers for value in answer_numbers):
        failures.append("grounding")

    valid_used, preferred_id, citation_invalid = _citation_selection(used_chunk_ids, chunks)
    if citation_invalid:
        failures.append("citation")

    if "advice" in failures or "grounding" in failures:
        action = "regenerate"
    elif "performance" in failures:
        action = "deflect"
    elif "citation" in failures:
        action = "replace_citation"
    elif "length" in failures:
        action = "truncate"
    else:
        action = "accept"

    ok = action in {"accept", "truncate", "replace_citation"}
    return ValidationResult(
        ok=ok,
        failures=list(dict.fromkeys(failures)),
        action=action,
        answer=sanitized,
        used_chunk_ids=valid_used,
        citation_chunk_id=preferred_id,
        redacted=redacted,
    )


def needs_regeneration(result: ValidationResult) -> bool:
    return result.action == "regenerate"


def needs_extractive(result: ValidationResult) -> bool:
    return result.action == "regenerate"


__all__ = [
    "extract_numbers",
    "needs_extractive",
    "needs_regeneration",
    "split_sentences",
    "truncate_sentences",
    "validate_answer",
]
