"""P4 — Retrieval: query MiniLM, Chroma top-k, filter, dedupe, MMR-lite.

The retriever is deterministic and LLM-free. A compact section router maps
question keywords to the corpus's fixed sections and adds that metadata filter;
this compensates for MiniLM's weak ranking of short queries against long
chunks. The rest of the pipeline follows the contract: score = 1 - cosine
distance, threshold, dedupe by (fund, section), Jaccard MMR-lite, top 4.

Debug artifacts store only hashes, ids, and scores — never the raw question.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Sequence

from app.config import DISPLAY_NAMES, settings
from app.errors import RetrievalError
from app.logging import get_logger
from app.models.schemas import RetrievalResult, RetrievedChunk, SectionName
from app.rag.embedder import embed_query, get_model
from app.rag.indexer import get_collection

log = get_logger(__name__)

MMR_JACCARD = 0.6
PREVIEW_CHARS = 100
DEBUG_DIR = "debug"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")
_SEPARATOR_RE = re.compile(r"[-_/]+")

# A compact English stopword list; tokens carry the factual signal.
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does doing for from
    had has have having he her here hers him his how i if in into is it its just
    may me might more most my no nor not of on once only or other our out over
    own same she should so some such than that the their them then there these
    they this those to too under until up very was we were what when where which
    while who whom why will with would you your yours
    """.split()
)

# Fund houses outside the five-page allowlist. A closed-corpus question that
# names one returns no hits instead of forcing an HDFC chunk. P5a's resolver
# will extend this into a full alias/fuzzy resolution.
_OTHER_FUND_HOUSE_RE = re.compile(
    r"\b(?:sbi|icici|axis|kotak|nippon|dsp|uti|tata|franklin|hsbc|bandhan|"
    r"mirae|parag parikh|motilal oswal|aditya birla|sundaram|edelweiss|"
    r"invesco|canara robeco|idfc|pgim|quant|shriram|taurus|whiteoak|360 one)\b",
    re.IGNORECASE,
)
_UNCOVERED_CATEGORY_RE = re.compile(r"\bsmall[\s-]?cap\b", re.IGNORECASE)

# Priority order matters when a question matches more than one section.
_SECTION_RULES: tuple[tuple[SectionName, re.Pattern[str], str], ...] = (
    (
        SectionName.amc_profile,
        re.compile(
            r"\baum\b|\bassets under management\b|\btotal assets\b|\bceo\b|"
            r"\bchief executive\b|\bregistration\b|\bincorporat(?:ed|ion)\b|"
            r"\bsponsor\b|\btrustee\b|\bcio\b",
            re.IGNORECASE,
        ),
        "AMC profile total AUM",
    ),
    (
        SectionName.exit_load,
        re.compile(r"\bexit[\s-]?load\b|\bredemption charges?\b", re.IGNORECASE),
        "exit load",
    ),
    (
        SectionName.expense_ratio,
        re.compile(r"\bexpense[\s-]?ratio\b|\bter\b|\btotal expense\b", re.IGNORECASE),
        "expense ratio",
    ),
    (
        SectionName.min_investment,
        re.compile(
            r"\bmin(?:imum)?\.?\s+(?:sip|investment|lumpsum)\b|\bsip\b|\blumpsum\b",
            re.IGNORECASE,
        ),
        "minimum SIP investment",
    ),
    (
        SectionName.lock_in,
        re.compile(r"\block[\s-]?in\b", re.IGNORECASE),
        "lock in period",
    ),
    (
        SectionName.benchmark,
        re.compile(r"\bbenchmark\b|\bindex tracked\b", re.IGNORECASE),
        "benchmark index",
    ),
    (
        SectionName.risk,
        re.compile(r"\brisk(?:ometer)?\b|\brisk level\b", re.IGNORECASE),
        "risk level",
    ),
    (
        SectionName.scheme_list,
        re.compile(r"\bschemes?\b|\blist of funds?\b|\bscheme list\b", re.IGNORECASE),
        "list of schemes",
    ),
    (
        SectionName.objective,
        re.compile(r"\bobjective\b|\baim\b|\bseeks? to\b", re.IGNORECASE),
        "investment objective",
    ),
    (
        SectionName.fund_house,
        re.compile(r"\bfund house\b|\bamc\b|\bregistrar\b|\bcustodian\b", re.IGNORECASE),
        "fund house",
    ),
    (
        SectionName.managers,
        re.compile(r"\bmanagers?\b|\bmanages?\b|\bmanaged by\b", re.IGNORECASE),
        "fund managers",
    ),
    (
        SectionName.overview,
        re.compile(
            r"\blaunch(?:ed)?\b|\binception\b|\boverview\b|\babout\b|\bnav\b|"
            r"\bnet asset value\b|\bfund size\b",
            re.IGNORECASE,
        ),
        "fund overview launch date",
    ),
)


_SECTION_EXCLUSIONS: dict[SectionName, set[SectionName]] = {
    # "fund house" is more specific than "manages"; "AMC profile" is more
    # specific than either. "scheme list" is more specific than "about".
    SectionName.fund_house: {SectionName.managers},
    SectionName.amc_profile: {SectionName.fund_house, SectionName.managers},
    SectionName.scheme_list: {SectionName.overview},
}


def _normalize_question(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise RetrievalError("question must be a non-empty string")
    return _WHITESPACE_RE.sub(" ", question.strip())


def route_sections(question: str) -> list[SectionName]:
    """Return every section whose keyword rule matches, in priority order."""
    text = _normalize_question(question)
    routed: list[SectionName] = []
    for section, pattern, _ in _SECTION_RULES:
        if section not in routed and pattern.search(text):
            routed.append(section)
    excluded: set[SectionName] = set()
    for section in routed:
        excluded.update(_SECTION_EXCLUSIONS.get(section, set()))
    return [section for section in routed if section not in excluded]


def detect_out_of_corpus(question: str) -> str | None:
    """Closed-corpus guard for fund houses/categories the five pages lack."""
    if _OTHER_FUND_HOUSE_RE.search(question):
        return "other_fund_house"
    if _UNCOVERED_CATEGORY_RE.search(question):
        return "uncovered_category"
    return None


def compute_query_hash(
    question: str,
    fund_slug: str | None = None,
    sections: Sequence[SectionName] | None = None,
) -> str:
    """Stable hash for debug filenames; the raw question is never written."""
    normalized = _normalize_question(question).lower()
    payload = normalized
    if fund_slug:
        payload = f"{payload}\x00{fund_slug.strip().lower()}"
    if sections:
        payload = f"{payload}\x00{','.join(section.value for section in sections)}"
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def score_from_distance(distance: float | int | None) -> float:
    """Cosine space returns a distance; convert to a clamped similarity."""
    if distance is None:
        return 0.0
    value = float(distance)
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, 1.0 - value))


def tokenize(text: str) -> set[str]:
    """Lowercase alphanumerics, minus stopwords, for Jaccard overlap."""
    return {
        token
        for token in _TOKEN_RE.findall(text.lower())
        if token not in _STOPWORDS
    }


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def format_preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    preview = _WHITESPACE_RE.sub(" ", text).strip()
    if len(preview) <= limit:
        return preview
    return preview[: limit - 1].rstrip() + "…"


def expand_query(
    question: str,
    *,
    fund_slug: str | None = None,
    sections: Sequence[SectionName] | None = None,
) -> str:
    """Add trusted fund/section words that are absent from the raw question."""
    normalized = _normalize_question(question)
    parts = [normalized]
    if fund_slug:
        display = DISPLAY_NAMES.get(fund_slug, fund_slug.replace("_", " "))
        if display.lower() not in normalized.lower():
            parts.append(display)

    flat = _SEPARATOR_RE.sub(" ", normalized.lower())
    for section, _, expansion in _SECTION_RULES:
        if sections is not None and section not in sections:
            continue
        if expansion.lower() not in flat:
            parts.append(expansion)
    return _WHITESPACE_RE.sub(" ", " ".join(parts))


def _where_clause(
    fund_slug: str | None,
    sections: Sequence[SectionName],
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if fund_slug:
        clauses.append({"fund_slug": fund_slug})
    if sections:
        clauses.append({"section": {"$in": [section.value for section in sections]}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def select_chunks(
    candidates: Sequence[RetrievedChunk],
    *,
    threshold: float | None = None,
    keep: int | None = None,
) -> list[RetrievedChunk]:
    """Threshold → dedupe by (fund, section) → MMR-lite → cap at ``keep``."""
    min_score = settings.retrieval_min_score if threshold is None else threshold
    max_keep = settings.retrieval_keep if keep is None else keep
    if not 0.0 <= min_score <= 1.0:
        raise RetrievalError(f"threshold must be in [0, 1], got {min_score}")
    if max_keep < 1:
        raise RetrievalError(f"keep must be >= 1, got {max_keep}")

    ordered = sorted(candidates, key=lambda hit: (-hit.score, hit.chunk_id))
    deduped: list[RetrievedChunk] = []
    seen: set[tuple[str, str]] = set()
    for hit in ordered:
        if hit.score < min_score:
            continue
        key = (hit.fund_slug, hit.section.value)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(hit)

    survivors: list[RetrievedChunk] = []
    for hit in deduped:
        tokens = tokenize(hit.text)
        if any(jaccard(tokens, tokenize(other.text)) > MMR_JACCARD for other in survivors):
            continue
        survivors.append(hit)
        if len(survivors) >= max_keep:
            break
    return survivors


def _metadata_chunk(
    *,
    chunk_id: str,
    document: str | None,
    metadata: dict[str, Any] | None,
    distance: float | int | None,
) -> RetrievedChunk | None:
    if not document or not str(document).strip():
        return None
    raw = metadata or {}
    slug = str(raw.get("fund_slug") or "")
    if not slug:
        return None
    try:
        section = SectionName(str(raw.get("section") or ""))
    except ValueError:
        log.warning("retrieval_bad_section", chunk_id=chunk_id, section=raw.get("section"))
        return None
    score = score_from_distance(distance)
    try:
        return RetrievedChunk(
            chunk_id=str(raw.get("chunk_id") or chunk_id),
            doc_id=str(raw.get("doc_id") or slug),
            fund_slug=slug,
            fund_name=DISPLAY_NAMES.get(slug, slug.replace("_", " ").title()),
            section=section,
            section_title=str(raw.get("section_title") or section.value.replace("_", " ").title()),
            text=str(document),
            url=str(raw.get("url") or ""),
            source_domain=str(raw.get("source_domain") or "groww.in"),
            fetched_at=str(raw.get("fetched_at") or ""),
            nav_date=str(raw["nav_date"]) if raw.get("nav_date") else None,
            ordinal=int(raw.get("ordinal") or 0),
            score=score,
        )
    except Exception as exc:  # malformed metadata must not poison retrieval
        log.warning("retrieval_bad_metadata", chunk_id=chunk_id, error=type(exc).__name__)
        return None


def _parse_chroma_result(result: dict[str, Any]) -> list[RetrievedChunk]:
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    distances = result.get("distances") or []
    if not ids or not ids[0]:
        return []

    row_ids = ids[0]
    row_documents = documents[0] if documents and documents[0] else [None] * len(row_ids)
    row_metadatas = metadatas[0] if metadatas and metadatas[0] else [None] * len(row_ids)
    row_distances = distances[0] if distances and distances[0] else [None] * len(row_ids)

    hits: list[RetrievedChunk] = []
    for index, chunk_id in enumerate(row_ids):
        document = row_documents[index] if index < len(row_documents) else None
        metadata = row_metadatas[index] if index < len(row_metadatas) else None
        distance = row_distances[index] if index < len(row_distances) else None
        hit = _metadata_chunk(
            chunk_id=str(chunk_id),
            document=document,
            metadata=metadata,
            distance=distance,
        )
        if hit is not None:
            hits.append(hit)
    return hits


def retrieve(
    question: str,
    *,
    fund_slug: str | None = None,
    collection: Any | None = None,
    threshold: float | None = None,
    top_k: int | None = None,
    keep: int | None = None,
    write_debug: bool = True,
    debug_dir: Path | str | None = None,
) -> RetrievalResult:
    """Return up to ``keep`` deduplicated chunks or an explicit empty result."""
    normalized = _normalize_question(question)
    slug = fund_slug.strip().lower() if isinstance(fund_slug, str) else None
    slug = slug or None
    sections = route_sections(normalized)
    guard = detect_out_of_corpus(normalized)

    min_score = settings.retrieval_min_score if threshold is None else threshold
    limit = settings.retrieval_top_k if top_k is None else top_k
    max_keep = settings.retrieval_keep if keep is None else keep
    if not 0.0 <= min_score <= 1.0:
        raise RetrievalError(f"threshold must be in [0, 1], got {min_score}")
    if limit < 1:
        raise RetrievalError(f"top_k must be >= 1, got {limit}")
    if max_keep < 1:
        raise RetrievalError(f"keep must be >= 1, got {max_keep}")

    query_hash = compute_query_hash(normalized, slug, sections)
    candidates: list[RetrievedChunk] = []
    reason: str | None = None
    collection_count = 0

    target = None if guard else (collection if collection is not None else get_collection(create=False))
    if not guard and target is not None:
        # One-time import/model load belongs to startup, not retrieval latency.
        try:
            get_model()
        except Exception as exc:
            raise RetrievalError("query embedding failed") from exc

    started = time.perf_counter()
    if target is not None:
        collection_count = int(target.count())
    if guard or target is None or collection_count == 0:
        reason = "no_hits"
    else:
        expanded = expand_query(normalized, fund_slug=slug, sections=sections)
        try:
            vector = embed_query(expanded)
        except Exception as exc:
            raise RetrievalError("query embedding failed") from exc

        kwargs: dict[str, Any] = {
            "query_embeddings": [vector.tolist()],
            "n_results": min(limit, collection_count),
            "include": ["documents", "metadatas", "distances"],
        }
        where = _where_clause(slug, sections)
        if where:
            kwargs["where"] = where
        try:
            raw = target.query(**kwargs)
        except Exception as exc:
            raise RetrievalError("vector query failed") from exc
        candidates = _parse_chroma_result(raw)
        if not candidates:
            reason = "no_hits"

    chunks = select_chunks(candidates, threshold=min_score, keep=max_keep)
    if not chunks and reason is None:
        reason = "low_score"

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    result = RetrievalResult(
        query_hash=query_hash,
        fund_slug=slug,
        sections=sections,
        guard=guard,
        threshold=min_score,
        top_k=limit,
        candidates=candidates,
        chunks=chunks,
        reason=reason,
        retrieval_ms=elapsed_ms,
    )

    if write_debug:
        write_debug_record(result, debug_dir=debug_dir)

    log.info(
        "retrieval_completed",
        query_hash=query_hash,
        filter=slug,
        sections=[section.value for section in sections],
        guard=guard,
        collection_count=collection_count,
        candidates=len(candidates),
        survivors=len(chunks),
        reason=reason,
        retrieval_ms=round(elapsed_ms, 2),
    )
    return result


def build_debug_record(result: RetrievalResult) -> dict[str, Any]:
    """JSON-safe debug record: ids/scores only, never the raw question."""
    filters: dict[str, Any] = {}
    if result.fund_slug:
        filters["fund_slug"] = result.fund_slug
    if result.sections:
        filters["sections"] = [section.value for section in result.sections]
    return {
        "query_hash": result.query_hash,
        "filter": filters or None,
        "guard": result.guard,
        "threshold": result.threshold,
        "top_k": result.top_k,
        "hits": [
            {
                "chunk_id": hit.chunk_id,
                "score": round(hit.score, 6),
                "section": hit.section.value,
                "fund_slug": hit.fund_slug,
            }
            for hit in result.candidates
        ],
        "survivors": [
            {
                "chunk_id": hit.chunk_id,
                "score": round(hit.score, 6),
                "section": hit.section.value,
                "fund_slug": hit.fund_slug,
            }
            for hit in result.chunks
        ],
        "reason": result.reason,
        "retrieval_ms": round(result.retrieval_ms, 2),
    }


def _debug_paths(
    query_hash: str,
    debug_dir: Path | str | None,
) -> tuple[Path, Path]:
    if debug_dir is None:
        root = settings.processed_dir / DEBUG_DIR
        latest = settings.processed_dir / "retrieval_debug.json"
    else:
        root = Path(debug_dir)
        latest = root / "retrieval_debug.json"
    digest = query_hash.split(":", 1)[-1]
    return root / f"{digest}.json", latest


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp.replace(path)


def write_debug_record(
    result: RetrievalResult,
    *,
    debug_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Write the per-query record and the latest copy; never fail retrieval."""
    payload = build_debug_record(result)
    per_query, latest = _debug_paths(result.query_hash, debug_dir)
    try:
        _atomic_json(per_query, payload)
        _atomic_json(latest, payload)
    except OSError as exc:
        log.warning(
            "retrieval_debug_write_failed",
            query_hash=result.query_hash,
            error=type(exc).__name__,
        )
    return per_query, latest


__all__ = [
    "MMR_JACCARD",
    "PREVIEW_CHARS",
    "build_debug_record",
    "compute_query_hash",
    "detect_out_of_corpus",
    "expand_query",
    "format_preview",
    "jaccard",
    "retrieve",
    "route_sections",
    "score_from_distance",
    "select_chunks",
    "tokenize",
    "write_debug_record",
]
