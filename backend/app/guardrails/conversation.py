"""Lightweight conversational layer — greetings, thanks, goodbyes, capabilities.

Deterministic matching in the same style as ``intent.py``. Greeting, thanks,
and goodbye patterns are **full-message** matches only, so a greeting attached
to a real question (``Hi, what is the exit load?``) does not match and still
reaches RAG. Capability questions may carry polite framing but must not
contain a factual topic.

The pipeline runs this after the PII and injection gates, so safety refusals
always win, and before intent classification and retrieval, so basic
conversation never touches the vector store or the LLM.
"""

from __future__ import annotations

import re

from app.guardrails.intent import detect_fact

GREETING = "greeting"
THANKS = "thanks"
GOODBYE = "goodbye"
CAPABILITIES = "capabilities"

_GREETING_RE = re.compile(
    r"(?:hi|hello|hey)(?:\s+there)?|good\s+(?:morning|afternoon|evening)"
)
_THANKS_RE = re.compile(
    r"(?:thanks?|thank\s+you|thx)(?:\s+(?:so\s+much|very\s+much))?"
)
_GOODBYE_RE = re.compile(
    r"(?:bye|goodbye|good\s+bye|see\s+you)(?:\s+(?:later|soon|again))?"
)
_CAPABILITIES_RE = re.compile(
    r"\b(?:what\s+can\s+you\s+do|how\s+can\s+you\s+help(?:\s+me)?|"
    r"who\s+are\s+you|what\s+do\s+you\s+do|introduce\s+yourself|"
    r"your\s+(?:name|purpose))\b"
)


def _normalized(text: str) -> str:
    normalized = text.strip().lower()
    normalized = re.sub(r"[.!?,;]+$", "", normalized).strip()
    return re.sub(r"\s+", " ", normalized)


def detect_conversation_kind(text: str) -> str | None:
    """Return greeting/thanks/goodbye/capabilities, or None for RAG."""
    normalized = _normalized(text)
    if not normalized:
        return None
    if _GREETING_RE.fullmatch(normalized):
        return GREETING
    if _THANKS_RE.fullmatch(normalized):
        return THANKS
    if _GOODBYE_RE.fullmatch(normalized):
        return GOODBYE
    if _CAPABILITIES_RE.search(normalized) and not detect_fact(text):
        return CAPABILITIES
    return None


__all__ = [
    "CAPABILITIES",
    "GOODBYE",
    "GREETING",
    "THANKS",
    "detect_conversation_kind",
]
