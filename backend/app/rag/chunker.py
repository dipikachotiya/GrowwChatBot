"""P2 — section-first chunking with deterministic IDs and embed headers.

One canonical section becomes one chunk when it fits under the MiniLM ceiling.
Long prose is split with the configured recursive splitter; long tables are
split by rows, and every group keeps the table header. Nothing here merges
unrelated sections or invents facts.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.errors import ChunkingError
from app.logging import get_logger
from app.models.schemas import Chunk, PageRecord, PageSection, SectionName
from app.rag.loader import sha256_text
from app.rag.tokens import MAX_EMBED_TOKENS, count_tokens, tokenizer_available

log = get_logger(__name__)

SECTION_TITLES: dict[SectionName, str] = {
    SectionName.overview: "Fund overview",
    SectionName.expense_ratio: "Expense ratio",
    SectionName.exit_load: "Exit load",
    SectionName.min_investment: "Minimum investment",
    SectionName.lock_in: "ELSS lock-in",
    SectionName.risk: "Risk",
    SectionName.benchmark: "Benchmark",
    SectionName.objective: "Investment objective",
    SectionName.fund_house: "Fund house",
    SectionName.managers: "Fund management",
    SectionName.amc_profile: "AMC profile",
    SectionName.scheme_list: "Scheme list",
}

TABLE_SECTIONS = {
    SectionName.min_investment,
    SectionName.exit_load,
    SectionName.scheme_list,
}

CHUNK_SIZE = 750
CHUNK_OVERLAP = 120
RETRY_SIZE = 500
RETRY_OVERLAP = 80
TABLE_TARGET_TOKENS = 180
MIN_CHUNKS = 40
MAX_CHUNKS = 150
ESTIMATE_MIN = 60
ESTIMATE_MAX = 100

TokenCounter = Callable[[str], int]


@dataclass
class ChunkBatch:
    chunks: list[Chunk]
    duplicates_removed: int = 0
    warnings: list[str] = field(default_factory=list)
    tokenizer: str = "minilm"


def embed_header(fund_name: str, section_title: str) -> str:
    return f"Fund: {fund_name} | Section: {section_title} | "


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _fits(text: str, header: str, counter: TokenCounter) -> bool:
    return counter(header + text) <= MAX_EMBED_TOKENS


def _splitter(size: int, overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " "],
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
        keep_separator=True,
        strip_whitespace=True,
    )


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def _split_words(sentence: str, header: str, counter: TokenCounter) -> list[str]:
    """Last-resort split for a single sentence that exceeds the ceiling."""
    pieces: list[str] = []
    buffer: list[str] = []
    for word in sentence.split():
        trial = " ".join([*buffer, word]).strip()
        if buffer and not _fits(trial, header, counter):
            pieces.append(" ".join(buffer).strip())
            buffer = [word]
        else:
            buffer.append(word)
    if buffer:
        pieces.append(" ".join(buffer).strip())

    for piece in pieces:
        if not _fits(piece, header, counter):
            raise ChunkingError(
                f"single word exceeds {MAX_EMBED_TOKENS} tokens: {piece[:60]!r}"
            )
    return pieces


def _hard_split(text: str, header: str, counter: TokenCounter) -> list[str]:
    """Sentence/word fallback used only when the recursive splitter cannot fit."""
    pieces: list[str] = []
    current: list[str] = []
    for sentence in _sentences(text):
        if not _fits(sentence, header, counter):
            if current:
                pieces.append(" ".join(current).strip())
                current = []
            pieces.extend(_split_words(sentence, header, counter))
            continue

        candidate = " ".join([*current, sentence]).strip()
        if current and not _fits(candidate, header, counter):
            pieces.append(" ".join(current).strip())
            current = [sentence]
        else:
            current.append(sentence)

    if current:
        pieces.append(" ".join(current).strip())
    return [piece for piece in pieces if piece]


def _split_prose(
    text: str,
    header: str,
    counter: TokenCounter,
    warnings: list[str],
) -> list[str]:
    if _fits(text, header, counter):
        return [text]

    for size, overlap in ((CHUNK_SIZE, CHUNK_OVERLAP), (RETRY_SIZE, RETRY_OVERLAP)):
        pieces = _splitter(size, overlap).split_text(text)
        pieces = [piece.strip() for piece in pieces if piece.strip()]
        if pieces and all(_fits(piece, header, counter) for piece in pieces):
            return pieces

    log.warning("forced_split", chars=len(text), preview=_normalized(text)[:80])
    warnings.append(f"forced_split: {_normalized(text)[:60]}")
    return _hard_split(text, header, counter)


def _looks_like_table(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    return sum(1 for line in lines if ":" in line) / len(lines) >= 0.5


def _table_header_and_rows(text: str, heading: str) -> tuple[str, list[str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return heading, []
    first = lines[0]
    # A real header row has labels but no "label: value" pairs.
    if ":" not in first:
        return first, lines[1:]
    return heading, lines


def _split_table(
    text: str,
    heading: str,
    header: str,
    counter: TokenCounter,
    warnings: list[str],
) -> list[str]:
    if _fits(text, header, counter):
        return [text]

    table_header, rows = _table_header_and_rows(text, heading)
    if not rows:
        return _split_prose(text, header, counter, warnings)

    groups: list[str] = []
    current: list[str] = []
    for row in rows:
        candidate = "\n".join([table_header, *current, row])
        if current and counter(header + candidate) > TABLE_TARGET_TOKENS:
            groups.append("\n".join([table_header, *current]))
            current = [row]
        else:
            current.append(row)
    if current:
        groups.append("\n".join([table_header, *current]))

    for group in groups:
        if not _fits(group, header, counter):
            raise ChunkingError(
                f"table row exceeds {MAX_EMBED_TOKENS} tokens with its header: "
                f"{_normalized(group)[:80]!r}"
            )
    return groups


def _make_chunk(
    page: PageRecord,
    section: PageSection,
    title: str,
    text: str,
    ordinal: int,
    counter: TokenCounter,
) -> Chunk:
    text = text.strip()
    if not text:
        raise ChunkingError(f"{page.doc_id}/{section.section.value}: empty chunk text")
    embed_text = embed_header(page.fund_name, title) + text
    token_estimate = counter(embed_text)
    if token_estimate > MAX_EMBED_TOKENS:
        raise ChunkingError(
            f"{page.doc_id}/{section.section.value}: chunk {ordinal} has "
            f"{token_estimate} tokens (ceiling {MAX_EMBED_TOKENS})"
        )
    return Chunk(
        chunk_id=f"{page.fund_slug}::{section.section.value}::{ordinal}",
        doc_id=page.doc_id,
        fund_slug=page.fund_slug,
        fund_name=page.fund_name,
        section=section.section,
        section_title=title,
        text=text,
        embed_text=embed_text,
        url=page.url,
        source_domain="groww.in",
        fetched_at=page.fetched_at,
        nav_date=page.nav_date,
        content_hash=sha256_text(text),
        char_count=len(text),
        token_estimate=token_estimate,
        ordinal=ordinal,
    )


def _chunk_section(
    page: PageRecord,
    section: PageSection,
    counter: TokenCounter,
    warnings: list[str],
) -> tuple[list[Chunk], int]:
    title = SECTION_TITLES[section.section]
    header = embed_header(page.fund_name, title)

    if section.section in TABLE_SECTIONS or _looks_like_table(section.text):
        pieces = _split_table(section.text, section.heading, header, counter, warnings)
    else:
        pieces = _split_prose(section.text, header, counter, warnings)

    chunks: list[Chunk] = []
    seen: set[str] = set()
    duplicates = 0
    for piece in pieces:
        key = _normalized(piece)
        if not key:
            continue
        if key in seen:
            duplicates += 1
            log.info(
                "chunk_duplicate_removed",
                doc_id=page.doc_id,
                section=section.section.value,
            )
            continue
        seen.add(key)
        chunks.append(_make_chunk(page, section, title, piece, len(chunks), counter))
    return chunks, duplicates


def chunk_pages(
    pages: list[PageRecord],
    counter: TokenCounter | None = None,
) -> ChunkBatch:
    """Chunk every page section, in deterministic doc/section order."""
    if counter is None:
        counter = count_tokens
        tokenizer = "minilm" if tokenizer_available() else "heuristic"
    else:
        tokenizer = "custom"

    warnings: list[str] = []
    if tokenizer == "heuristic":
        warnings.append("tokenizer_unavailable: using ceil(chars/4)")

    chunks: list[Chunk] = []
    duplicates = 0
    for page in sorted(pages, key=lambda item: item.doc_id):
        for section in sorted(page.sections, key=lambda item: item.ordinal):
            section_chunks, removed = _chunk_section(page, section, counter, warnings)
            chunks.extend(section_chunks)
            duplicates += removed

    for chunk in chunks:
        if chunk.token_estimate > MAX_EMBED_TOKENS:
            raise ChunkingError(
                f"{chunk.chunk_id}: {chunk.token_estimate} tokens exceeds "
                f"{MAX_EMBED_TOKENS}"
            )

    log.info(
        "pages_chunked",
        pages=len(pages),
        chunks=len(chunks),
        duplicates_removed=duplicates,
        tokenizer=tokenizer,
        max_tokens=max((chunk.token_estimate for chunk in chunks), default=0),
    )
    return ChunkBatch(
        chunks=chunks,
        duplicates_removed=duplicates,
        warnings=warnings,
        tokenizer=tokenizer,
    )


def validate_chunk_count(batch: ChunkBatch) -> None:
    """Hard-fail outside the build bounds; warn outside the expected range."""
    count = len(batch.chunks)
    if not MIN_CHUNKS <= count <= MAX_CHUNKS:
        raise ChunkingError(
            f"chunk count {count} outside hard range {MIN_CHUNKS}-{MAX_CHUNKS}"
        )
    if count < ESTIMATE_MIN:
        batch.warnings.append(f"chunk_count_below_estimate: {count} < {ESTIMATE_MIN}")
    elif count > ESTIMATE_MAX:
        batch.warnings.append(f"chunk_count_above_estimate: {count} > {ESTIMATE_MAX}")


def build_report(batch: ChunkBatch) -> dict[str, object]:
    tokens = [chunk.token_estimate for chunk in batch.chunks]
    per_doc = Counter(chunk.doc_id for chunk in batch.chunks)
    per_section = Counter(chunk.section.value for chunk in batch.chunks)
    return {
        "total_chunks": len(batch.chunks),
        "per_doc": dict(sorted(per_doc.items())),
        "per_section": dict(sorted(per_section.items())),
        "max_token_estimate": max(tokens, default=0),
        "min_token_estimate": min(tokens, default=0),
        "duplicates_removed": batch.duplicates_removed,
        "warnings": list(batch.warnings),
        "tokenizer": batch.tokenizer,
    }


__all__ = [
    "CHUNK_OVERLAP",
    "CHUNK_SIZE",
    "ChunkBatch",
    "MAX_CHUNKS",
    "MIN_CHUNKS",
    "SECTION_TITLES",
    "TABLE_SECTIONS",
    "build_report",
    "chunk_pages",
    "embed_header",
    "validate_chunk_count",
]
