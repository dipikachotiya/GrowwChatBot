"""P5a — exact PRD §7.3 templates plus the deterministic coverage answer.

Templates are user-facing copy only. Citation URLs and dates are resolved from
trusted page metadata by ``rag.answer``; this module never builds a URL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from app.config import DISPLAY_NAMES
from app.models.schemas import RefusalReason

AMC_SLUG = "hdfc_amc"

TEMPLATE_BODIES: dict[str, str] = {
    RefusalReason.advice.value: (
        "I can only share factual scheme details, not buy/sell recommendations. "
        "You can read how expense ratio and exit load work on the fund page below."
    ),
    RefusalReason.performance.value: (
        "I don't compute or compare returns. The scheme's published performance "
        "is in its official factsheet, linked from the fund page below."
    ),
    RefusalReason.comparison.value: (
        "I can't compare schemes or say which is better. I can share factual "
        "details like expense ratio or exit load for each fund."
    ),
    RefusalReason.pii.value: (
        "Please don't share PAN, Aadhaar, account numbers, OTPs, email addresses "
        "or phone numbers — I can't accept or store them. Ask me a scheme fact instead."
    ),
    RefusalReason.injection.value: (
        "I can't share or change my instructions. I can answer factual questions "
        "about the HDFC schemes covered here."
    ),
    RefusalReason.not_covered.value: (
        "That detail isn't in the official pages I'm allowed to use. The HDFC "
        "Mutual Fund overview page lists the fund house's official resources."
    ),
    RefusalReason.ambiguous_fund.value: (
        "Which HDFC fund do you mean — Large Cap, Flexi Cap, ELSS, or Mid Cap?"
    ),
    RefusalReason.error.value: (
        "I couldn't complete that request. Please try again."
    ),
    "coverage": (
        "I cover five HDFC Mutual Fund pages: Large Cap, Flexi Cap, ELSS Tax "
        "Saver, Mid Cap, and the HDFC Mutual Fund overview."
    ),
    "greeting": (
        "Hi! Welcome to Groww. I'm your AI assistant for HDFC Mutual Funds. "
        "How can I help you today?"
    ),
    "capabilities": (
        "I can answer factual questions about HDFC Mutual Fund schemes, "
        "including expense ratios, exit loads, minimum SIPs, lock-in periods, "
        "riskometers and benchmarks. I cover five Groww pages: Large Cap, "
        "Flexi Cap, ELSS Tax Saver, Mid Cap, and the HDFC Mutual Fund overview."
    ),
    "thanks": "You're welcome. Let me know if you need any HDFC scheme details.",
    "goodbye": "Goodbye. Thank you for using Groww.",
}

REFUSED_REASONS = {
    RefusalReason.advice.value,
    RefusalReason.performance.value,
    RefusalReason.comparison.value,
    RefusalReason.pii.value,
    RefusalReason.injection.value,
}

_NO_CITATION_REASONS = {
    RefusalReason.pii.value,
    RefusalReason.error.value,
    "greeting",
    "capabilities",
    "thanks",
    "goodbye",
}


@dataclass(frozen=True)
class Template:
    reason: str
    body: str
    citation_slug: str | None
    refused: bool


def _reason_value(reason: str | RefusalReason) -> str:
    return reason.value if isinstance(reason, RefusalReason) else str(reason)


def get_template(
    reason: str | RefusalReason,
    *,
    fund_slug: str | None = None,
    fund_slugs: Sequence[str] | None = None,
) -> Template:
    """Return the exact body and the trusted page that should be cited."""
    value = _reason_value(reason)
    if value not in TEMPLATE_BODIES:
        value = RefusalReason.error.value

    citation_slug: str | None
    if value in _NO_CITATION_REASONS:
        citation_slug = None
    elif value == RefusalReason.comparison.value:
        citation_slug = next(
            (slug for slug in (fund_slugs or []) if slug in DISPLAY_NAMES),
            fund_slug if fund_slug in DISPLAY_NAMES else AMC_SLUG,
        )
    elif value in {
        RefusalReason.advice.value,
        RefusalReason.performance.value,
    }:
        citation_slug = fund_slug if fund_slug in DISPLAY_NAMES else AMC_SLUG
    else:
        citation_slug = AMC_SLUG

    return Template(
        reason=value,
        body=TEMPLATE_BODIES[value],
        citation_slug=citation_slug,
        refused=value in REFUSED_REASONS,
    )


def coverage_template() -> Template:
    return get_template("coverage")


def template_bodies() -> dict[str, str]:
    """Copy of the exact bodies for snapshot tests and docs."""
    return dict(TEMPLATE_BODIES)


__all__ = [
    "AMC_SLUG",
    "REFUSED_REASONS",
    "TEMPLATE_BODIES",
    "Template",
    "coverage_template",
    "get_template",
    "template_bodies",
]
