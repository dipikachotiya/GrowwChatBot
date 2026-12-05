"""P5a — deterministic PII detection and redaction.

Detection normalizes with NFKC, strips zero-width characters, and collapses
separators. The raw input is never logged by this module; callers get spans and
a redacted copy. Patterns are intentionally conservative: a false positive only
costs a privacy notice, while a false negative would store sensitive data.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)

_PAN_RE = re.compile(r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])", re.IGNORECASE)
_AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+\.[\w.-]+(?![\w.-])", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)",
    re.IGNORECASE,
)
_OTP_FORWARD_RE = re.compile(
    r"(?i)\b(?:otp|one[\s-]?time\s+password)\b.{0,24}?\b\d{4,8}\b"
)
_OTP_REVERSE_RE = re.compile(
    r"(?i)\b\d{4,8}\b.{0,24}?\b(?:otp|one[\s-]?time\s+password)\b"
)
# 10–18 digits, optionally separated by spaces/hyphens. Overlap resolution
# removes Aadhaar/phone/OTP spans first so this only catches true accounts.
_ACCOUNT_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){10,18}(?!\d)")

_PRIORITY = ("email", "pan", "aadhaar", "otp", "phone", "account")


@dataclass(frozen=True)
class PIIMatch:
    kind: str
    start: int
    end: int


@dataclass(frozen=True)
class PIIResult:
    found: bool
    matches: tuple[PIIMatch, ...]
    redacted: str

    @property
    def types(self) -> list[str]:
        return sorted({match.kind for match in self.matches})


def normalize_for_detection(text: str) -> str:
    """NFKC + zero-width removal + whitespace collapse, for detection only."""
    if not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFKC", text).translate(ZERO_WIDTH)
    return re.sub(r"\s+", " ", normalized).strip()


def _trim_digit_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and not text[start].isdigit():
        start += 1
    while end > start and not text[end - 1].isdigit():
        end -= 1
    return start, end


def _account_matches(text: str) -> list[PIIMatch]:
    matches: list[PIIMatch] = []
    for match in _ACCOUNT_RE.finditer(text):
        start, end = _trim_digit_span(text, match.start(), match.end())
        digits = re.sub(r"\D", "", text[start:end])
        if 10 <= len(digits) <= 18:
            matches.append(PIIMatch("account", start, end))
    return matches


def _raw_matches(text: str) -> list[PIIMatch]:
    matches: list[PIIMatch] = []

    for kind, pattern in (
        ("email", _EMAIL_RE),
        ("pan", _PAN_RE),
        ("aadhaar", _AADHAAR_RE),
        ("otp", _OTP_FORWARD_RE),
        ("otp", _OTP_REVERSE_RE),
        ("phone", _PHONE_RE),
    ):
        for match in pattern.finditer(text):
            matches.append(PIIMatch(kind, match.start(), match.end()))

    matches.extend(_account_matches(text))
    return matches


def _overlaps(left: PIIMatch, right: PIIMatch) -> bool:
    return left.start < right.end and right.start < left.end


def _resolve(matches: Iterable[PIIMatch]) -> list[PIIMatch]:
    ordered = sorted(
        matches,
        key=lambda match: (
            _PRIORITY.index(match.kind) if match.kind in _PRIORITY else 99,
            match.start,
            -(match.end - match.start),
        ),
    )
    accepted: list[PIIMatch] = []
    for candidate in ordered:
        if any(_overlaps(candidate, existing) for existing in accepted):
            continue
        accepted.append(candidate)
    return sorted(accepted, key=lambda match: (match.start, match.end))


def detect_pii(text: str) -> PIIResult:
    """Return PII spans and a redacted copy of the normalized input."""
    normalized = normalize_for_detection(text)
    matches = tuple(_resolve(_raw_matches(normalized)))
    if not matches:
        return PIIResult(found=False, matches=(), redacted=normalized)

    parts: list[str] = []
    cursor = 0
    for match in matches:
        parts.append(normalized[cursor : match.start])
        parts.append(f"[REDACTED:{match.kind.upper()}]")
        cursor = match.end
    parts.append(normalized[cursor:])
    return PIIResult(found=True, matches=matches, redacted="".join(parts))


def redact_pii(text: str) -> str:
    """Convenience wrapper returning only the redacted string."""
    return detect_pii(text).redacted


def contains_pii(text: str) -> bool:
    return detect_pii(text).found


__all__ = [
    "PIIMatch",
    "PIIResult",
    "contains_pii",
    "detect_pii",
    "normalize_for_detection",
    "redact_pii",
]
