"""P5b — citation and extractive answer assembly from trusted metadata.

The model's text is never used to build a link. Citation URLs, titles, sections,
and dates come from retrieved chunk metadata or ``pages.jsonl``. The extractive
fallback covers the six core factual sections and is also used by the offline
evaluation path.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Sequence
from zoneinfo import ZoneInfo

from app.config import DISPLAY_NAMES, is_allowed_url, settings
from app.models.schemas import Citation, PageRecord, RetrievedChunk, SectionName

IST = ZoneInfo("Asia/Kolkata")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)


def _date_part(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    if _DATE_RE.match(text) and len(text) == 10:
        return text
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:10] if _DATE_RE.match(text[:10]) else None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(IST)
    return parsed.date().isoformat()


def format_last_updated(fetched_at: str | None) -> str:
    return _date_part(fetched_at) or ""


@lru_cache(maxsize=8)
def _read_pages(path: str) -> dict[str, PageRecord]:
    target = Path(path)
    if not target.exists():
        return {}
    records: dict[str, PageRecord] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = PageRecord.model_validate_json(line)
        except Exception:
            continue
        records[record.doc_id] = record
    return records


def pages_index(path: Path | str | None = None) -> dict[str, PageRecord]:
    target = Path(path) if path is not None else settings.processed_dir / "pages.jsonl"
    return _read_pages(str(target))


def get_page_record(slug: str | None) -> PageRecord | None:
    if not slug:
        return None
    return pages_index().get(slug)


def citation_from_chunk(chunk: RetrievedChunk | None) -> Citation | None:
    if chunk is None or not is_allowed_url(chunk.url):
        return None
    last_updated = format_last_updated(chunk.fetched_at)
    if not last_updated:
        return None
    return Citation(
        url=chunk.url,
        title="HDFC Mutual Fund" if chunk.fund_slug == "hdfc_amc" else chunk.fund_name,
        section=chunk.section.value,
        last_updated=last_updated,
    )


def citation_for_slug(slug: str | None) -> Citation | None:
    page = get_page_record(slug)
    if page is None or not is_allowed_url(page.url):
        return None
    last_updated = format_last_updated(page.fetched_at)
    if not last_updated:
        return None
    section = "amc_profile" if page.doc_id == "hdfc_amc" else "overview"
    return Citation(
        url=page.url,
        title="HDFC Mutual Fund"
        if page.doc_id == "hdfc_amc"
        else DISPLAY_NAMES.get(page.doc_id, page.title),
        section=section,
        last_updated=last_updated,
    )


def select_citation_chunk(
    used_chunk_ids: Sequence[str],
    chunks: Sequence[RetrievedChunk],
    *,
    preferred_id: str | None = None,
) -> RetrievedChunk | None:
    if not chunks:
        return None
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if preferred_id and preferred_id in by_id:
        return by_id[preferred_id]
    used = [by_id[chunk_id] for chunk_id in used_chunk_ids if chunk_id in by_id]
    if used:
        return max(used, key=lambda chunk: (chunk.score, chunk.chunk_id))
    return max(chunks, key=lambda chunk: (chunk.score, chunk.chunk_id))


def build_citation(
    used_chunk_ids: Sequence[str],
    chunks: Sequence[RetrievedChunk],
    *,
    preferred_id: str | None = None,
) -> Citation | None:
    return citation_from_chunk(
        select_citation_chunk(used_chunk_ids, chunks, preferred_id=preferred_id)
    )


def _clean_value(value: str) -> str:
    return value.strip().rstrip(".;, ").strip()


def _template(fund: str, section: SectionName, value: str) -> str | None:
    if section is SectionName.expense_ratio:
        return f"{fund} has an expense ratio of {value}%."
    if section is SectionName.exit_load:
        return f"{fund} charges an exit load of {value}."
    if section is SectionName.min_investment:
        return f"The minimum SIP for {fund} is {value}."
    if section is SectionName.lock_in:
        return f"{fund} has a lock-in of {value}."
    if section is SectionName.risk:
        return f"{fund} is classified as {value}."
    if section is SectionName.benchmark:
        return f"The benchmark for {fund} is {value}."
    return None


def extractive_answer(chunk: RetrievedChunk | None) -> str | None:
    """Render a one-sentence answer for one of the six core sections."""
    if chunk is None:
        return None
    text = _URL_RE.sub(" ", chunk.text)
    fund = chunk.fund_name
    section = chunk.section

    if section is SectionName.expense_ratio:
        match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
        if match:
            return _template(fund, section, match.group(1))

    elif section is SectionName.exit_load:
        match = re.search(r"(?im)^\s*exit\s+load\s*:\s*([^.\n]+)", text)
        if match:
            value = _clean_value(match.group(1))
            if value.lower() == "nil":
                value = "Nil"
            return _template(fund, section, value)

    elif section is SectionName.min_investment:
        match = re.search(r"(?i)\bSIP\b[^\n₹]{0,24}(₹\s?[\d,]+)", text)
        if not match:
            match = re.search(r"(₹\s?[\d,]+)", text)
        if match:
            return _template(fund, section, match.group(1).replace(" ", ""))

    elif section is SectionName.lock_in:
        match = re.search(r"(\d+\s*(?:years?|yrs?))", text, re.IGNORECASE)
        if match:
            return _template(fund, section, _clean_value(match.group(1)))

    elif section is SectionName.risk:
        match = re.search(
            r"(Very High Risk|High Risk|Moderate Risk|Low Risk|Very Low Risk)",
            text,
            re.IGNORECASE,
        )
        if match:
            label = match.group(1)
            label = " ".join(word.capitalize() for word in label.split())
            return _template(fund, section, label)

    elif section is SectionName.benchmark:
        match = re.search(r"(?i)benchmark\s*[:\-]\s*([^.\n]+)", text)
        if match:
            return _template(fund, section, _clean_value(match.group(1)))

    return None


def generic_extractive_answer(
    chunk: RetrievedChunk | None,
    question: str,
) -> str | None:
    """Pick the most question-relevant grounded sentence from a chunk.

    This is a safe last-resort for non-core sections when the LLM is unavailable
    or the offline evaluation path is used. It never invents text or numbers.
    """
    if chunk is None:
        return None
    text = _URL_RE.sub(" ", chunk.text)
    parts = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", text)
        if part.strip()
    ]
    if not parts:
        return None

    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "in", "is", "it", "its", "of", "on", "or", "the", "this", "to", "was",
        "what", "when", "where", "which", "who", "why", "with", "you", "your",
    }
    question_tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", question.lower())
        if token not in stopwords
    }
    part_tokens = [set(re.findall(r"[a-z0-9]+", part.lower())) for part in parts]
    document_frequency: dict[str, int] = {}
    for tokens in part_tokens:
        for token in tokens:
            document_frequency[token] = document_frequency.get(token, 0) + 1

    wants_year = bool(
        re.search(r"\b(?:when|launch(?:ed)?|date|year|inception)\b", question, re.IGNORECASE)
    )
    wants_number = bool(
        re.search(
            r"\b(?:aum|nav|expense|ratio|sip|minimum|number|registration|"
            r"how\s+many|how\s+much|what\s+is)\b",
            question,
            re.IGNORECASE,
        )
    )

    best: str | None = None
    best_score = float("-inf")
    for index, (part, tokens) in enumerate(zip(parts, part_tokens)):
        score = 0.0
        for token in question_tokens & tokens:
            score += 1.0 / max(1, document_frequency.get(token, 1))
        if re.search(r"\d", part):
            if wants_number:
                score += 2.0
            if wants_year and re.search(r"\b(?:19|20)\d{2}\b", part):
                score += 5.0
        if 20 <= len(part) <= 320:
            score += 0.5
        score -= index * 0.001
        if score > best_score:
            best_score = score
            best = part

    if not best:
        return None
    cleaned = best.strip()
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def load_chunks(path: Path | str | None = None) -> dict[str, dict]:
    """Load raw chunk records for evaluation/debug lookups."""
    target = Path(path) if path is not None else settings.processed_dir / "chunks.jsonl"
    if not target.exists():
        return {}
    records: dict[str, dict] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        chunk_id = payload.get("chunk_id")
        if isinstance(chunk_id, str):
            records[chunk_id] = payload
    return records


__all__ = [
    "build_citation",
    "citation_for_slug",
    "citation_from_chunk",
    "extractive_answer",
    "format_last_updated",
    "generic_extractive_answer",
    "get_page_record",
    "load_chunks",
    "pages_index",
    "select_citation_chunk",
]
