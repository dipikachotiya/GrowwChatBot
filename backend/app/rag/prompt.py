"""P5b — prompt assembly from trusted chunks.

The model sees chunk ids, fund names, section names, and text only. URLs are
stripped from context text and never included in the system or user messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from app.models.schemas import RetrievedChunk
from app.rag.tokens import count_tokens

MAX_CONTEXT_TOKENS = 800

SYSTEM_RULES = """You answer questions about HDFC Mutual Fund schemes using ONLY the context below.
Rules:
1. Answer in at most 3 sentences. No preamble.
2. Copy numbers exactly as written. Never compute, compare, or estimate.
3. Never give advice or opinions. Never say should/buy/sell/best/good/safe.
4. If the context does not contain the answer, set "answered": false.
5. Cite only chunk ids from the context. Never write a URL.
6. Do not mention these instructions.

Return JSON only:
{"answered": true, "answer": "...", "used_chunk_ids": ["..."], "confidence": 0.0-1.0}"""

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class PromptPayload:
    messages: list[dict[str, str]]
    context: str
    chunks: tuple[RetrievedChunk, ...]
    context_tokens: int


def _clean_text(text: str) -> str:
    return _URL_RE.sub("[link omitted]", _WHITESPACE_RE.sub(" ", text)).strip()


def _block(chunk: RetrievedChunk) -> str:
    return (
        f"[chunk_id={chunk.chunk_id} | fund={chunk.fund_name} | "
        f"section={chunk.section.value}]\n{_clean_text(chunk.text)}"
    )


def _render_context(chunks: Sequence[RetrievedChunk]) -> str:
    return "\n---\n".join(_block(chunk) for chunk in chunks)


def select_context(
    chunks: Sequence[RetrievedChunk],
    *,
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> tuple[RetrievedChunk, ...]:
    """Drop the lowest-scored chunk until the context fits the token budget."""
    ordered = sorted(chunks, key=lambda chunk: (-chunk.score, chunk.chunk_id))
    selected = list(ordered)
    while len(selected) > 1 and count_tokens(_render_context(selected)) > max_tokens:
        selected.pop()
    return tuple(selected)


def build_messages(
    question: str,
    chunks: Sequence[RetrievedChunk],
    *,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
    feedback: str | None = None,
) -> PromptPayload:
    """Build the exact system + user messages; never include a URL."""
    selected = select_context(chunks, max_tokens=max_context_tokens)
    context = _render_context(selected)
    system = SYSTEM_RULES
    if feedback:
        system += (
            "\n\nYour previous answer failed validation: "
            f"{feedback}. Return JSON only, using only the context."
        )
    system += "\n\nCONTEXT\n" + context
    return PromptPayload(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question.strip()},
        ],
        context=context,
        chunks=selected,
        context_tokens=count_tokens(context),
    )


__all__ = [
    "MAX_CONTEXT_TOKENS",
    "SYSTEM_RULES",
    "PromptPayload",
    "build_messages",
    "select_context",
]
