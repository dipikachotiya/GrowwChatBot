"""RAG stage 1b — turn a cached Groww page into section-labeled text.

The cleaner is deliberately structural, not heuristic: it targets the stable
class prefixes Groww uses for each block, strips the chrome, and fails loudly
with ``ExtractionError`` when a required section disappears. A silent empty
page is worse than a failed build.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from typing import Iterable
from urllib.parse import unquote_plus

from selectolax.lexbor import LexborHTMLParser

from app.config import CorpusDocument
from app.errors import ExtractionError
from app.logging import get_logger
from app.models.schemas import PageRecord, PageSection, SectionName
from app.rag.loader import RawPage, sha256_text

log = get_logger(__name__)

ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
MIN_PAGE_TEXT_CHARS = 2_000
MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

NOISE_SELECTORS = [
    "script", "style", "noscript", "svg", "iframe", "form", "button",
    "input", "select", "nav", "footer",
    "[class*='holdings']",
    "[class*='returnsAndRankings']",
    "[class*='returnCalculator']",
    "[class*='seoNavigationSection']",
    "[class*='rodal']",
    "[class*='dropdownUI']",
    "[class*='header2025']",
    "[class*='footer_']",
    "[class*='cookie']",
    "[class*='appDownload']",
    "[class*='compareSimilar']",
]

REQUIRED_SECTIONS: dict[str, set[SectionName]] = {
    "scheme": {
        SectionName.overview,
        SectionName.objective,
        SectionName.benchmark,
        SectionName.expense_ratio,
        SectionName.exit_load,
        SectionName.min_investment,
        SectionName.risk,
        SectionName.fund_house,
        SectionName.managers,
    },
    "elss": {
        SectionName.overview,
        SectionName.objective,
        SectionName.benchmark,
        SectionName.expense_ratio,
        SectionName.exit_load,
        SectionName.min_investment,
        SectionName.lock_in,
        SectionName.risk,
        SectionName.fund_house,
        SectionName.managers,
    },
    "amc": {SectionName.amc_profile, SectionName.scheme_list},
}

SECTION_ORDER = [
    SectionName.overview,
    SectionName.objective,
    SectionName.benchmark,
    SectionName.expense_ratio,
    SectionName.exit_load,
    SectionName.min_investment,
    SectionName.lock_in,
    SectionName.risk,
    SectionName.fund_house,
    SectionName.managers,
    SectionName.amc_profile,
    SectionName.scheme_list,
]


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def clean_text(value: str) -> str:
    """NFKC, unify currency, drop zero-width chars, collapse whitespace."""
    if not value:
        return ""
    text = unicodedata.normalize("NFKC", value)
    text = text.translate(ZERO_WIDTH).replace("\xa0", " ")
    text = re.sub(r"\bRs\.?\s*", "₹", text)
    text = re.sub(r"₹\s+", "₹", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return text.strip()


def node_text(node) -> str:
    if node is None:
        return ""
    return clean_text(node.text(separator=" ", strip=True) or "")


def first(tree, selector: str):
    return tree.css_first(selector)


def parse_nav_date(raw: str | None) -> str | None:
    """'27 Nov '26' -> '2026-11-27'. Unknown formats return None (never invent)."""
    if not raw:
        return None
    match = re.search(r"(\d{1,2})\s+([A-Za-z]{3})[a-z]*\.?\s*'?\s*(\d{2,4})", raw)
    if not match:
        return None
    day = int(match.group(1))
    month = MONTHS.get(match.group(2).lower())
    year = int(match.group(3))
    if month is None:
        return None
    if year < 100:
        year += 2000
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


@dataclass
class HeaderFacts:
    nav_date: str | None = None
    nav_value: str | None = None
    min_sip: str | None = None
    aum: str | None = None
    expense_ratio: str | None = None
    risk: str | None = None
    category: str | None = None
    sub_category: str | None = None
    lock_in_years: int | None = None


def _filter_value(tree, key: str) -> str | None:
    """Read a Groww filter chip such as href='...?risk=["Very High"]'."""
    for anchor in tree.css("a[href]"):
        href = anchor.attributes.get("href") or ""
        if f"{key}=" not in href:
            continue
        decoded = unquote_plus(href)
        boundary = r"(?:^|[?&])" if key == "cat" else ""
        match = re.search(rf'{boundary}{key}=\["([^"]+)"\]', decoded)
        if match:
            return clean_text(match.group(1))
    return None


def extract_header_facts(tree, h1_section_text: str) -> HeaderFacts:
    facts = HeaderFacts()
    details = first(tree, "[class*='fundDetails_fundDetailsContainer']")
    text = node_text(details)

    nav_match = re.search(
        r"NAV[:\s]*(\d{1,2}\s+[A-Za-z]{3}\s*'?\s*\d{2,4})\s*₹?\s*([\d,]+(?:\.\d+)?)", text
    )
    if nav_match:
        facts.nav_date = parse_nav_date(nav_match.group(1))
        facts.nav_value = nav_match.group(2)

    sip = re.search(r"Min\.\s*for\s*SIP\s*₹?\s*([\d,]+)", text)
    if sip:
        facts.min_sip = sip.group(1)

    aum = re.search(r"Fund size\s*\(AUM\)\s*₹?\s*([\d,]+(?:\.\d+)?)\s*(Cr|Crore|Lakh)", text)
    if aum:
        facts.aum = f"{aum.group(1)} {aum.group(2)}"

    expense = re.search(r"Expense ratio\s*([\d.]+)\s*%", text)
    if expense:
        facts.expense_ratio = expense.group(1)

    risk = _filter_value(tree, "risk")
    if risk:
        facts.risk = f"{risk} Risk"
    else:
        match = re.search(r"(Very High|High|Moderate|Low|Very Low)\s+Risk", h1_section_text)
        facts.risk = f"{match.group(1)} Risk" if match else None

    facts.category = _filter_value(tree, "cat")
    facts.sub_category = _filter_value(tree, "sub_cat")

    lock = re.search(r"(\d+)\s*Y\s*Lock-in", h1_section_text, re.IGNORECASE)
    if lock:
        facts.lock_in_years = int(lock.group(1))
    return facts


def _h1_text(tree) -> str:
    h1 = first(tree, "h1")
    return node_text(h1)


def _h1_section_text(tree) -> str:
    h1 = first(tree, "h1")
    if h1 is None:
        return ""
    node = h1.parent
    for _ in range(3):
        if node is None:
            break
        if node.tag == "section":
            return node_text(node)
        node = node.parent
    return node_text(h1.parent)


def _remove_noise(tree) -> None:
    for selector in NOISE_SELECTORS:
        if selector == "button":
            continue  # manager cards are <button>; handled below
        for node in tree.css(selector):
            node.decompose()
    noise_labels = {
        "view details", "see more", "view all", "check past data",
        "know more", "read more", "sign up", "download the app",
    }
    for node in tree.css("button"):
        text = node_text(node).lower()
        if not text or text in noise_labels:
            node.decompose()


# --------------------------------------------------------------------------- #
# Scheme page
# --------------------------------------------------------------------------- #
def _split_about(text: str) -> tuple[str, str, str]:
    marker_obj = text.find("Investment Objective")
    marker_bench = text.find("Fund benchmark")
    overview = text
    objective = ""
    benchmark = ""
    if marker_obj >= 0:
        overview = text[:marker_obj]
        rest = text[marker_obj + len("Investment Objective") :]
        if marker_bench >= 0 and marker_bench > marker_obj:
            objective = text[marker_obj + len("Investment Objective") : marker_bench]
            benchmark = text[marker_bench + len("Fund benchmark") :]
        else:
            objective = rest
    elif marker_bench >= 0:
        overview = text[:marker_bench]
        benchmark = text[marker_bench + len("Fund benchmark") :]
    benchmark = re.split(r"Scheme Information Document", benchmark)[0]
    return overview.strip(" ;"), objective.strip(" ;"), benchmark.strip(" ;")


def _overview_text(raw: str, facts: HeaderFacts) -> str:
    """Drop Groww's AMC-level AUM sentence and restate the fund-level facts."""
    text = re.sub(
        r"The fund currently has an Asset Under Management\s*\(AUM\) of ₹[\d,.]+\s*Cr"
        r" and the Latest NAV as of \d{1,2}\s+\w+\s+\d{4} is ₹[\d,.]+\.?",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s{2,}", " ", text).strip(" ;")
    if text and not text.endswith((".", "!", "?")):
        text += "."
    extras: list[str] = []
    if facts.aum:
        extras.append(f"Fund size (AUM): ₹{facts.aum}.")
    if facts.nav_value and facts.nav_date:
        extras.append(f"Latest NAV: ₹{facts.nav_value} (as of {facts.nav_date}).")
    return clean_text(" ".join([text, *extras]))


def _min_investment_text(tree) -> str:
    container = first(tree, "[class*='minInvestments_tableContainer']")
    text = node_text(container)
    if not text:
        return ""
    lines = []
    patterns = [
        (r"Min\.\s*for\s*1st investment\s*₹?\s*([\d,]+)", "Min. for 1st investment"),
        (r"Min\.\s*for\s*2nd investment\s*₹?\s*([\d,]+)", "Min. for 2nd investment"),
        (r"Min\.\s*for\s*SIP\s*₹?\s*([\d,]+)", "Min. for SIP"),
    ]
    for pattern, label in patterns:
        match = re.search(pattern, text)
        if match:
            lines.append(f"{label}: ₹{match.group(1)}")
    return "\n".join(lines) if lines else text


def _exit_load_text(tree) -> str:
    container = first(tree, "[class*='exitLoadStampDutyTax_contentContainer']")
    if container is None:
        return ""
    lines: list[str] = []
    for section in container.css("[class*='exitLoadStampDutyTax_section__']"):
        heading_node = section.css_first("h4")
        heading = node_text(heading_node)
        body = node_text(section)
        if heading:
            body = body.replace(heading, "", 1).strip()
        if heading.lower().startswith("tax implication"):
            line = f"Tax implication: {body}" if body else heading
        elif heading.lower().startswith("stamp duty"):
            line = f"{heading}."
        elif heading.lower().startswith("exit load"):
            value = body or heading
            value = re.sub(r"^(?:Exit load\s*)+", "", value, flags=re.IGNORECASE)
            value = re.sub(r"^of\s+", "", value, flags=re.IGNORECASE).strip(" .")
            if not value:
                continue
            line = f"Exit load: {value}."
        else:
            continue
        if line not in lines:
            lines.append(line)
    return "\n".join(lines)


def _managers_text(tree) -> str:
    names: list[str] = []
    for node in tree.css("[class*='fundManagement_cardText']"):
        text = node_text(node)
        match = re.match(
            r"(.+?)\s+([A-Z][a-z]{2}\s+\d{4}\s*-\s*(?:Present|[A-Z][a-z]{2}\s+\d{4}))$",
            text,
        )
        if match:
            names.append(f"{match.group(1).strip()} ({match.group(2).strip()})")
    return "Fund managers: " + "; ".join(names) + "." if names else ""


def _fund_house_text(tree) -> str:
    keep = (
        "Rank (total assets)",
        "Date of Incorporation",
        "Launch Date",
        "Custodian",
        "Registrar & Transfer Agent",
    )
    lines: list[str] = []
    name_node = first(tree, "[class*='fundHouse_contentSection']")
    amc_name = node_text(name_node)
    if amc_name:
        lines.append(f"Fund house: {amc_name}")
    for item in tree.css("[class*='fundHouse_infoItem']"):
        text = node_text(item)
        for label in keep:
            if text.startswith(label):
                value = text[len(label) :].strip(" :")
                if value and value not in {"-", "--"}:
                    lines.append(f"{label}: {value}")
                break
    if not lines:
        container = first(tree, "[class*='fundHouse_contentSection']")
        if container is not None:
            lines.append(node_text(container))
    return "\n".join(lines)


def _risk_text(facts: HeaderFacts) -> str:
    parts = []
    if facts.risk:
        parts.append(f"Risk level: {facts.risk}.")
    category = " ".join(part for part in (facts.category, facts.sub_category) if part)
    if category:
        parts.append(f"Category: {category}.")
    return " ".join(parts)


def clean_scheme_page(tree, doc: CorpusDocument) -> list[PageSection]:
    h1_text = _h1_text(tree)
    facts = extract_header_facts(tree, _h1_section_text(tree))

    about_node = first(tree, "[class*='investmentObjective_container']")
    about = node_text(about_node)
    heading_prefix = f"About {h1_text}"
    if about.startswith(heading_prefix):
        about = about[len(heading_prefix) :].strip(" ;")
    overview, objective, benchmark = _split_about(about)

    entries: list[tuple[SectionName, str, str]] = []

    overview_text = _overview_text(overview, facts) if overview else ""
    if overview_text:
        entries.append((SectionName.overview, f"About {h1_text}", overview_text))
    if objective:
        entries.append((SectionName.objective, "Investment objective", objective))
    if benchmark:
        entries.append((SectionName.benchmark, "Fund benchmark", f"Fund benchmark: {benchmark}."))
    if facts.expense_ratio:
        entries.append(
            (SectionName.expense_ratio, "Expense ratio", f"Expense ratio: {facts.expense_ratio}%.")
        )
    exit_load = _exit_load_text(tree)
    if exit_load:
        entries.append((SectionName.exit_load, "Exit load, stamp duty and tax", exit_load))
    minimum = _min_investment_text(tree)
    if minimum:
        entries.append((SectionName.min_investment, "Minimum investments", minimum))
    if facts.lock_in_years:
        entries.append(
            (
                SectionName.lock_in,
                "ELSS lock-in",
                f"ELSS lock-in: {facts.lock_in_years} years.",
            )
        )
    risk = _risk_text(facts)
    if risk:
        entries.append((SectionName.risk, "Risk", risk))
    fund_house = _fund_house_text(tree)
    if fund_house:
        entries.append((SectionName.fund_house, "Fund house", fund_house))
    managers = _managers_text(tree)
    if managers:
        entries.append((SectionName.managers, "Fund management", managers))

    return [
        PageSection(section=section, heading=heading, text=clean_text(text), ordinal=index)
        for index, (section, heading, text) in enumerate(entries)
        if text.strip()
    ]


# --------------------------------------------------------------------------- #
# AMC page
# --------------------------------------------------------------------------- #
AMC_KEEP_ROWS = {
    "Mutual fund name",
    "Asset management company name",
    "AMC Incorporation Date",
    "Sponsor name",
    "Trustee organisation",
    "CIO",
    "MD",
    "CEO",
    "Total AUM (as of end of last quarter)",
}


def _table_rows(table) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in table.css("tr"):
        cells = [node_text(cell) for cell in row.css("td, th")]
        if any(cells):
            rows.append(cells)
    return rows


def _amc_header(tree) -> str:
    for section in tree.css("section"):
        text = node_text(section)
        if text.startswith("HDFC Mutual Fund") and "AUM" in text:
            match = re.match(
                r"(HDFC Mutual Fund AUM ₹[\d,.]+Cr No of Schemes \d+ AMC Age \d+ years)", text
            )
            return match.group(1) if match else text
    return ""


def _amc_key_information(tree) -> str:
    for table in tree.css("table"):
        rows = _table_rows(table)
        if not rows:
            continue
        flat = " ".join(cell for row in rows for cell in row)
        if "Mutual fund name" not in flat:
            continue
        lines = []
        for row in rows:
            if len(row) < 2:
                continue
            label, value = row[0], row[1]
            if label in AMC_KEEP_ROWS and value:
                lines.append(f"{label}: {value}")
        return "\n".join(lines)
    return ""


def _amc_description(tree) -> str:
    for section in tree.css("section"):
        text = node_text(section)
        if text.startswith("HDFC Mutual Fund") and "asset management" in text.lower():
            match = re.search(
                r"HDFC Asset Management Company Ltd\.\s*received approval.*", text
            )
            if match:
                return match.group(0).strip()
    return ""


def _amc_scheme_list(tree) -> str:
    for table in tree.css("table"):
        rows = _table_rows(table)
        if not rows:
            continue
        header = [cell.lower() for cell in rows[0]]
        if not any("fund name" in cell for cell in header):
            continue
        index = {name: i for i, name in enumerate(header)}

        def cell(row: list[str], *names: str) -> str:
            for name in names:
                for key, position in index.items():
                    if name in key and position < len(row):
                        return row[position]
            return ""

        lines: list[str] = []
        for row in rows[1:]:
            name = cell(row, "fund name")
            if not name or name.lower() == "view all":
                continue
            parts = [name]

            category = cell(row, "category")
            if category:
                parts.append(f"Category: {category}")

            risk = cell(row, "risk")
            if risk:
                parts.append(f"Risk: {risk if 'risk' in risk.lower() else risk + ' Risk'}")

            nav = cell(row, "nav")
            if nav and nav not in {"-", "--"}:
                parts.append(f"NAV: {nav if nav.startswith('₹') else '₹' + nav}")

            expense = cell(row, "expense ratio")
            if expense and expense not in {"-", "--"}:
                parts.append(
                    f"Expense ratio: {expense if expense.endswith('%') else expense + '%'}"
                )

            size = cell(row, "fund size")
            if size and size not in {"-", "--"}:
                parts.append(f"Fund size: {size}")

            exit_load = re.sub(
                r"^(?:Exit load\s*)+", "", cell(row, "exit load"), flags=re.IGNORECASE
            )
            exit_load = re.sub(r"^of\s+", "", exit_load, flags=re.IGNORECASE)
            exit_load = exit_load.replace("See more", "").strip(" .")
            if exit_load and exit_load not in {"-", "--"}:
                parts.append(f"Exit load: {exit_load}")

            lines.append(" | ".join(parts))
        return "\n".join(lines)
    return ""


def clean_amc_page(tree, doc: CorpusDocument) -> list[PageSection]:
    header = _amc_header(tree)
    description = _amc_description(tree)
    key_info = _amc_key_information(tree)
    profile = "\n".join(part for part in (header, description, key_info) if part)
    scheme_list = _amc_scheme_list(tree)

    entries: list[tuple[SectionName, str, str]] = []
    if profile:
        entries.append((SectionName.amc_profile, "Key information about HDFC Mutual Fund", profile))
    if scheme_list:
        entries.append((SectionName.scheme_list, "List of HDFC Mutual Fund schemes", scheme_list))

    return [
        PageSection(section=section, heading=heading, text=clean_text(text), ordinal=index)
        for index, (section, heading, text) in enumerate(entries)
        if text.strip()
    ]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _required_for(doc: CorpusDocument) -> set[SectionName]:
    if doc.role == "amc":
        return REQUIRED_SECTIONS["amc"]
    if doc.role == "elss":
        return REQUIRED_SECTIONS["elss"]
    return REQUIRED_SECTIONS["scheme"]


def clean_page(raw: RawPage, doc: CorpusDocument) -> PageRecord:
    tree = LexborHTMLParser(raw.html)
    title = _h1_text(tree) or doc.display_name

    _remove_noise(tree)

    body_text = node_text(tree.body)
    if len(body_text) < MIN_PAGE_TEXT_CHARS:
        raise ExtractionError(
            f"{doc.doc_id}: only {len(body_text)} chars of text after cleaning; "
            "page may require JavaScript"
        )

    if doc.role == "amc":
        sections = clean_amc_page(tree, doc)
    else:
        sections = clean_scheme_page(tree, doc)

    if not sections:
        raise ExtractionError(f"{doc.doc_id}: no sections extracted (markup changed?)")

    present = {section.section for section in sections}
    missing = _required_for(doc) - present
    if missing:
        raise ExtractionError(
            f"{doc.doc_id}: missing required sections "
            f"{sorted(section.value for section in missing)}"
        )

    ordered = sorted(sections, key=lambda section: SECTION_ORDER.index(section.section))
    ordered = [
        PageSection(
            section=section.section,
            heading=section.heading,
            text=section.text,
            ordinal=index,
        )
        for index, section in enumerate(ordered)
    ]

    facts = extract_header_facts(tree, _h1_section_text(tree)) if doc.role != "amc" else HeaderFacts()
    record = PageRecord(
        doc_id=doc.doc_id,
        url=raw.final_url,
        title=title,
        fund_slug=doc.fund_slug,
        fund_name=doc.display_name,
        role=doc.role,
        fetched_at=raw.fetched_at,
        nav_date=facts.nav_date,
        content_hash=raw.content_hash,
        sections=ordered,
    )
    log.info(
        "page_cleaned",
        doc_id=doc.doc_id,
        sections=[section.section.value for section in ordered],
        chars=sum(len(section.text) for section in ordered),
    )
    return record


def clean_pages(pairs: Iterable[tuple[RawPage, CorpusDocument]]) -> list[PageRecord]:
    records = [clean_page(raw, doc) for raw, doc in pairs]
    return sorted(records, key=lambda record: record.doc_id)


def text_fingerprint(record: PageRecord) -> str:
    """Stable hash of the cleaned page, used by the P1 report/tests."""
    return sha256_text("\n".join(section.text for section in record.sections))


__all__ = [
    "HeaderFacts",
    "clean_page",
    "clean_pages",
    "clean_text",
    "extract_header_facts",
    "parse_nav_date",
    "text_fingerprint",
]
