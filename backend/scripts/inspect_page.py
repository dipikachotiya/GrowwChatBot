"""Temporary P1 debugging helper: print the raw blocks the cleaner reads."""

from __future__ import annotations

import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from app.config import get_corpus, settings  # noqa: E402
from app.rag.cleaner import (  # noqa: E402
    _h1_section_text,
    _h1_text,
    _remove_noise,
    clean_page,
    extract_header_facts,
    node_text,
)
from app.rag.loader import _read_cache, html_path_for, meta_path_for  # noqa: E402


def main() -> int:
    doc_id = sys.argv[1]
    corpus = get_corpus()
    doc = corpus.by_slug[doc_id]
    raw = _read_cache(doc, html_path_for(doc), meta_path_for(doc))
    assert raw is not None
    tree = LexborHTMLParser(raw.html)
    print("H1:", _h1_text(tree))
    print("H1 SECTION:", _h1_section_text(tree)[:600])
    print("FACTS:", extract_header_facts(tree, _h1_section_text(tree)))
    for sel in (
        "[class*='investmentObjective_contentSection']",
        "[class*='fundManagement_cardText']",
        "[class*='fundHouse_infoItem']",
        "[class*='minInvestments_tableContainer']",
    ):
        print(f"\n--- {sel} ---")
        for node in tree.css(sel)[:12]:
            print("  ", node_text(node)[:300])
    print("\n--- benchmark nodes ---")
    for node in tree.css("[class*='benchmark']"):
        print("  ", node_text(node)[:300])
    _remove_noise(tree)
    print("\n--- cleaned sections ---")
    try:
        record = clean_page(raw, doc)
        for section in record.sections:
            print(f"[{section.section.value}] {section.heading} :: {section.text[:400]}")
    except Exception as exc:  # noqa: BLE001
        print("ERROR:", exc)
        for node in tree.css("[class*='investmentObjective_container']"):
            print("about:", node_text(node)[:800])
    return 0


if __name__ == "__main__":
    sys.exit(main())
