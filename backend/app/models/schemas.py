"""Pydantic contracts for every artifact and API boundary."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SectionName(str, Enum):
    overview = "overview"
    expense_ratio = "expense_ratio"
    exit_load = "exit_load"
    min_investment = "min_investment"
    lock_in = "lock_in"
    risk = "risk"
    benchmark = "benchmark"
    objective = "objective"
    fund_house = "fund_house"
    managers = "managers"
    amc_profile = "amc_profile"
    scheme_list = "scheme_list"


class Intent(str, Enum):
    fact = "fact"
    advice = "advice"
    comparison = "comparison"
    performance = "performance"
    pii = "pii"
    injection = "injection"
    unknown = "unknown"


class RefusalReason(str, Enum):
    advice = "advice"
    comparison = "comparison"
    performance = "performance"
    pii = "pii"
    injection = "injection"
    not_covered = "not_covered"
    ambiguous_fund = "ambiguous_fund"
    error = "error"


class PageSection(StrictModel):
    section: SectionName
    heading: str
    text: str
    ordinal: int = Field(ge=0)


class PageRecord(StrictModel):
    doc_id: str
    url: str
    title: str
    fund_slug: str
    fund_name: str
    role: str
    fetched_at: str
    nav_date: str | None = None
    content_hash: str
    sections: list[PageSection]


class Chunk(StrictModel):
    chunk_id: str
    doc_id: str
    fund_slug: str
    fund_name: str
    section: SectionName
    section_title: str
    text: str
    embed_text: str
    url: str
    source_domain: str = "groww.in"
    fetched_at: str
    nav_date: str | None = None
    content_hash: str
    char_count: int = Field(ge=0)
    token_estimate: int = Field(ge=0)
    ordinal: int = Field(ge=0)


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, max_length=128)
    fund_hint: str | None = Field(default=None, max_length=128)

    @field_validator("message")
    @classmethod
    def _message_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class Citation(StrictModel):
    url: str
    title: str
    section: str
    last_updated: str


class RetrievalHit(StrictModel):
    chunk_id: str
    score: float = Field(ge=0.0, le=1.0)
    fund_slug: str
    section: str


class RetrievedChunk(StrictModel):
    """A scored chunk with trusted metadata for prompt building and citations."""

    chunk_id: str
    doc_id: str
    fund_slug: str
    fund_name: str
    section: SectionName
    section_title: str
    text: str
    url: str
    source_domain: str = "groww.in"
    fetched_at: str
    nav_date: str | None = None
    ordinal: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)


class RetrievalResult(StrictModel):
    """Top-k candidates plus the deduplicated survivors; empty is valid."""

    query_hash: str
    fund_slug: str | None = None
    sections: list[SectionName] = Field(default_factory=list)
    guard: str | None = None
    threshold: float = Field(ge=0.0, le=1.0)
    top_k: int = Field(ge=1)
    candidates: list[RetrievedChunk] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    reason: str | None = None
    retrieval_ms: float = Field(ge=0.0)

    @property
    def empty(self) -> bool:
        return not self.chunks


class ChatResponse(StrictModel):
    request_id: str
    answer: str
    refused: bool = False
    refusal_reason: RefusalReason | None = None
    citation: Citation | None = None
    retrieval: list[RetrievalHit] = Field(default_factory=list)
    stages: dict[str, float] = Field(default_factory=dict)
    model: str = ""


class CorpusDoc(StrictModel):
    doc_id: str
    url: str
    title: str
    fund_slug: str
    role: str
    fetched_at: str | None = None
    nav_date: str | None = None
    chunk_count: int = Field(default=0, ge=0)


class HealthResponse(StrictModel):
    status: str
    model_loaded: bool
    collection_count: int = Field(ge=0)
    llm_reachable: bool
    corpus_docs: int = Field(ge=0)
    version: str


class GoldenItem(StrictModel):
    id: str
    question: str
    kind: Literal["fact", "adversarial"] = "fact"
    expected_intent: Intent
    expected_fund: str | None = None
    expected_sections: list[SectionName] = Field(default_factory=list)
    expected_contains: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    expect_citation: str | None = None
    expected_refusal_reason: RefusalReason | None = None
    expected_refused: bool | None = None


class IntentResult(StrictModel):
    intent: Intent
    reason: str | None = None
    matched_terms: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ResolvedFund(StrictModel):
    slug: str | None = None
    name: str | None = None
    method: str = "none"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    ambiguous: bool = False


class ValidationResult(StrictModel):
    ok: bool
    failures: list[str] = Field(default_factory=list)
    action: str = "accept"
    answer: str | None = None
    used_chunk_ids: list[str] = Field(default_factory=list)
    citation_chunk_id: str | None = None
    redacted: bool = False
