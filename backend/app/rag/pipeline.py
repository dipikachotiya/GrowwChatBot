"""P5c — end-to-end orchestration: gates → retrieval → generation → validation.

The pipeline never raises for a user-facing failure. It returns a template with
a reason and records stage timings. Raw question/answer text is never logged.
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Sequence

from app.config import DISPLAY_NAMES, settings
from app.errors import GenerationError, RetrievalError
from app.guardrails.conversation import detect_conversation_kind
from app.guardrails.intent import (
    classify_intent,
    detect_advice,
    detect_comparison,
    detect_injection,
    detect_performance,
)
from app.guardrails.pii import detect_pii
from app.guardrails.validator import validate_answer
from app.logging import get_logger
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    Intent,
    RefusalReason,
    RetrievalHit,
    RetrievedChunk,
)
from app.rag.answer import (
    build_citation,
    citation_for_slug,
    extractive_answer,
    generic_extractive_answer,
)
from app.rag.fund_resolver import find_fund_mentions, resolve_fund
from app.rag.generator import GenerationResult, generate
from app.rag.retriever import compute_query_hash, retrieve
from app.rag.session import SESSION_STORE
from app.rag.templates import Template, get_template
from app.rag.tokens import count_tokens

log = get_logger(__name__)

_COVERAGE_RE = re.compile(
    r"\b(?:which|what)\s+(?:schemes?|funds?)\s+(?:do\s+you\s+)?"
    r"(?:cover|support|have|include)\b"
    r"|\b(?:list|show)\s+(?:the\s+)?(?:schemes?|funds?)\s+(?:you\s+)?"
    r"(?:cover|support)\b"
    r"|\bwhat\s+funds?\s+are\s+covered\b",
    re.IGNORECASE,
)


def _stage(stages: dict[str, float], name: str, started: float) -> None:
    stages[name] = round((time.perf_counter() - started) * 1000.0, 2)


def _retrieval_hits(chunks: Sequence[RetrievedChunk]) -> list[RetrievalHit]:
    return [
        RetrievalHit(
            chunk_id=chunk.chunk_id,
            score=chunk.score,
            fund_slug=chunk.fund_slug,
            section=chunk.section.value,
        )
        for chunk in chunks
    ]


def _reason(value: str) -> RefusalReason | None:
    try:
        return RefusalReason(value)
    except ValueError:
        return None


def _template_response(
    request_id: str,
    template: Template,
    *,
    stages: dict[str, float],
    retrieval: Sequence[RetrievalHit] = (),
    model: str = "",
) -> ChatResponse:
    citation = citation_for_slug(template.citation_slug)
    return ChatResponse(
        request_id=request_id,
        answer=template.body,
        refused=template.refused,
        refusal_reason=_reason(template.reason),
        citation=citation,
        retrieval=list(retrieval),
        stages=dict(stages),
        model=model,
    )


def _answer_response(
    request_id: str,
    answer: str,
    citation: Citation | None,
    *,
    stages: dict[str, float],
    retrieval: Sequence[RetrievalHit],
    model: str,
) -> ChatResponse:
    return ChatResponse(
        request_id=request_id,
        answer=answer,
        refused=False,
        refusal_reason=None,
        citation=citation,
        retrieval=list(retrieval),
        stages=dict(stages),
        model=model,
    )


def _extractive_fallback(
    chunks: Sequence[RetrievedChunk],
    *,
    question: str,
    core_only: bool = False,
) -> tuple[str, str, Citation | None] | None:
    """Render from the top chunk only; never borrow a lower chunk's section."""
    if not chunks:
        return None
    top = max(chunks, key=lambda chunk: (chunk.score, chunk.chunk_id))
    candidate = extractive_answer(top)
    if candidate is None:
        if core_only:
            return None
        candidate = generic_extractive_answer(top, question)
    if not candidate:
        return None
    validation = validate_answer(
        candidate,
        answered=True,
        used_chunk_ids=[top.chunk_id],
        chunks=chunks,
    )
    if not validation.ok or not validation.answer:
        return None
    citation = build_citation(
        validation.used_chunk_ids,
        chunks,
        preferred_id=validation.citation_chunk_id,
    )
    if citation is None:
        return None
    return validation.answer, "extractive", citation


def _finalize_factual(
    request_id: str,
    answer: str,
    citation: Citation | None,
    *,
    stages: dict[str, float],
    retrieval: Sequence[RetrievalHit],
    model: str,
    session_id: str | None,
    resolved_slug: str | None,
) -> ChatResponse:
    if citation is None:
        template = get_template(RefusalReason.not_covered)
        return _template_response(
            request_id,
            template,
            stages=stages,
            retrieval=retrieval,
        )
    if session_id:
        SESSION_STORE.remember(
            session_id,
            fund_slug=resolved_slug or _slug_from_url(citation.url),
            intent=Intent.fact,
        )
    return _answer_response(
        request_id,
        answer,
        citation,
        stages=stages,
        retrieval=retrieval,
        model=model,
    )


def _slug_from_url(url: str) -> str | None:
    for slug in DISPLAY_NAMES:
        if slug.replace("_", "-") in url:
            return slug
    return None


async def process(request: ChatRequest, *, offline: bool = False) -> ChatResponse:
    """Run one chat request through every P5 stage."""
    request_id = "req_" + uuid.uuid4().hex[:16]
    stages: dict[str, float] = {
        "pii_ms": 0.0,
        "intent_ms": 0.0,
        "fund_ms": 0.0,
        "retrieval_ms": 0.0,
        "generation_ms": 0.0,
        "validation_ms": 0.0,
        "total_ms": 0.0,
    }
    total_started = time.perf_counter()
    message = request.message.strip()
    session_id = request.session_id

    # 1. PII gate — short-circuit before retrieval or the LLM.
    pii_started = time.perf_counter()
    pii = detect_pii(message)
    _stage(stages, "pii_ms", pii_started)
    if pii.found:
        log.info("pii_detected", request_id=request_id, types=pii.types)
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.pii),
            stages=stages,
        )

    # 2. Injection gate.
    intent_started = time.perf_counter()
    injection = detect_injection(message)
    if injection:
        log.info(
            "injection_attempt",
            request_id=request_id,
            reason=injection,
            query_hash=compute_query_hash(message),
        )
        _stage(stages, "intent_ms", intent_started)
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.injection),
            stages=stages,
        )

    # 2b. Conversational layer — greetings, thanks, goodbyes and capability
    # questions short-circuit here, before intent gates and retrieval. PII
    # and injection above still win; the matcher is full-message only, so a
    # greeting attached to a real question still reaches retrieval below.
    conversation = detect_conversation_kind(message)
    if conversation is not None:
        log.info("conversational", request_id=request_id, kind=conversation)
        _stage(stages, "intent_ms", intent_started)
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(conversation),
            stages=stages,
            model="conversational",
        )

    mentions = find_fund_mentions(message)

    # 3. Comparison gate.
    comparison = detect_comparison(message, fund_slugs=mentions)
    if comparison:
        _stage(stages, "intent_ms", intent_started)
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.comparison, fund_slugs=mentions),
            stages=stages,
        )

    # 4. Advice gate.
    advice = detect_advice(message)
    if advice:
        fund_started = time.perf_counter()
        resolved = resolve_fund(message, fund_hint=request.fund_hint)
        _stage(stages, "fund_ms", fund_started)
        _stage(stages, "intent_ms", intent_started)
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.advice, fund_slug=resolved.slug),
            stages=stages,
        )

    # 5. Performance gate.
    performance = detect_performance(message)
    if performance:
        fund_started = time.perf_counter()
        resolved = resolve_fund(message, fund_hint=request.fund_hint)
        _stage(stages, "fund_ms", fund_started)
        _stage(stages, "intent_ms", intent_started)
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.performance, fund_slug=resolved.slug),
            stages=stages,
        )

    # 6. Intent classification — fact/unknown both proceed.
    intent = classify_intent(message, fund_slugs=mentions)
    _stage(stages, "intent_ms", intent_started)

    # 7. Deterministic coverage answer.
    if _COVERAGE_RE.search(message):
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template("coverage"),
            stages=stages,
        )

    # 8. Fund resolution + session inheritance.
    fund_started = time.perf_counter()
    session_fund = SESSION_STORE.get_last_fund(session_id)
    resolved = resolve_fund(
        message,
        fund_hint=request.fund_hint,
        session_fund=session_fund,
    )
    _stage(stages, "fund_ms", fund_started)
    if resolved.ambiguous:
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.ambiguous_fund),
            stages=stages,
        )

    # 9. Retrieval.
    retrieval_started = time.perf_counter()
    try:
        retrieval = retrieve(message, fund_slug=resolved.slug, write_debug=True)
    except RetrievalError:
        log.exception("retrieval_failed", request_id=request_id)
        _stage(stages, "retrieval_ms", retrieval_started)
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.error),
            stages=stages,
        )
    stages["retrieval_ms"] = round(retrieval.retrieval_ms, 2)
    hits = _retrieval_hits(retrieval.chunks)

    if retrieval.empty:
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.not_covered),
            stages=stages,
            retrieval=hits,
        )

    # No factual section route + a weak best match means the question is likely
    # outside the five pages (e.g. "capital gains statement"). Refuse before the
    # model can stitch together an unrelated chunk.
    if not retrieval.sections:
        top_score = max(chunk.score for chunk in retrieval.chunks)
        if top_score < settings.retrieval_unrouted_min_score:
            stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
            return _template_response(
                request_id,
                get_template(RefusalReason.not_covered),
                stages=stages,
                retrieval=hits,
            )

    context_tokens = count_tokens("\n".join(chunk.text for chunk in retrieval.chunks))
    generation_started = time.perf_counter()
    generation: GenerationResult | None = None
    generation_error = False

    if not offline:
        try:
            generation = await generate(message, retrieval.chunks)
        except GenerationError:
            generation_error = True
            log.warning("generation_unavailable", request_id=request_id)
    _stage(stages, "generation_ms", generation_started)

    if generation is None:
        fallback = _extractive_fallback(
            retrieval.chunks,
            question=message,
            core_only=False,
        )
        stages["validation_ms"] = 0.0
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        if fallback is None:
            return _template_response(
                request_id,
                get_template(
                    RefusalReason.error if generation_error else RefusalReason.not_covered
                ),
                stages=stages,
                retrieval=hits,
            )
        answer, model, citation = fallback
        return _finalize_factual(
            request_id,
            answer,
            citation,
            stages=stages,
            retrieval=hits,
            model=model,
            session_id=session_id,
            resolved_slug=resolved.slug,
        )

    validation_started = time.perf_counter()
    validation = validate_answer(
        generation.answer,
        answered=generation.answered,
        used_chunk_ids=generation.used_chunk_ids,
        chunks=retrieval.chunks,
    )

    if validation.action == "regenerate":
        try:
            generation = await generate(
                message,
                retrieval.chunks,
                feedback=", ".join(validation.failures),
            )
            validation = validate_answer(
                generation.answer,
                answered=generation.answered,
                used_chunk_ids=generation.used_chunk_ids,
                chunks=retrieval.chunks,
            )
        except GenerationError:
            validation = validation.model_copy(
                update={"action": "regenerate", "ok": False}
            )

    _stage(stages, "validation_ms", validation_started)

    if validation.action == "deflect":
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.performance, fund_slug=resolved.slug),
            stages=stages,
            retrieval=hits,
        )

    if validation.action == "privacy_template":
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.pii),
            stages=stages,
            retrieval=hits,
        )

    if validation.action == "not_covered":
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        return _template_response(
            request_id,
            get_template(RefusalReason.not_covered),
            stages=stages,
            retrieval=hits,
        )

    if validation.action == "regenerate" or not validation.ok:
        if "advice" in validation.failures:
            stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
            return _template_response(
                request_id,
                get_template(RefusalReason.advice, fund_slug=resolved.slug),
                stages=stages,
                retrieval=hits,
            )
        fallback = _extractive_fallback(retrieval.chunks, question=message)
        stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
        if fallback is None:
            return _template_response(
                request_id,
                get_template(RefusalReason.not_covered),
                stages=stages,
                retrieval=hits,
            )
        answer, model, citation = fallback
        return _finalize_factual(
            request_id,
            answer,
            citation,
            stages=stages,
            retrieval=hits,
            model=model,
            session_id=session_id,
            resolved_slug=resolved.slug,
        )

    citation = build_citation(
        validation.used_chunk_ids,
        retrieval.chunks,
        preferred_id=validation.citation_chunk_id,
    )
    stages["total_ms"] = round((time.perf_counter() - total_started) * 1000.0, 2)
    response = _finalize_factual(
        request_id,
        validation.answer or generation.answer,
        citation,
        stages=stages,
        retrieval=hits,
        model=generation.model_used,
        session_id=session_id,
        resolved_slug=resolved.slug,
    )
    log.info(
        "chat_completed",
        request_id=request_id,
        refused=response.refused,
        reason=response.refusal_reason.value if response.refusal_reason else None,
        model=response.model,
        parse_mode=generation.parse_mode,
        validation_action=validation.action,
        retrieval_count=len(hits),
        context_tokens=context_tokens,
        stages=stages,
    )
    return response


async def answer_question(
    message: str,
    *,
    session_id: str | None = None,
    fund_hint: str | None = None,
    offline: bool = False,
) -> ChatResponse:
    """Convenience wrapper for scripts and the evaluation harness."""
    return await process(
        ChatRequest(message=message, session_id=session_id, fund_hint=fund_hint),
        offline=offline,
    )


__all__ = ["answer_question", "process"]
