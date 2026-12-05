"""P4 — inspect retrieval for a single question and write the debug artifact."""

from __future__ import annotations

import argparse
import json
import sys

import _bootstrap  # noqa: F401  (adds backend/ to sys.path)

from app.errors import GrowwChatbotError
from app.models.schemas import RetrievalResult, RetrievedChunk
from app.rag.retriever import build_debug_record, format_preview, retrieve


def _print_rows(title: str, hits: list[RetrievedChunk]) -> None:
    print(f"\n{title} ({len(hits)})")
    if not hits:
        print("  (none)")
        return
    print(
        f"  {'rank':>4}  {'score':>6}  {'chunk_id':<32}  {'section':<16}"
        f"  {'fund':<16}  preview"
    )
    for rank, hit in enumerate(hits, 1):
        print(
            f"  {rank:>4}  {hit.score:>6.4f}  {hit.chunk_id:<32}  {hit.section.value:<16}"
            f"  {hit.fund_slug:<16}  {format_preview(hit.text)}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect P4 retrieval for one question.")
    parser.add_argument("--question", required=True, help="question to retrieve for")
    parser.add_argument("--fund", default=None, help="optional fund_slug metadata filter")
    parser.add_argument("--json", action="store_true", help="print the debug record as JSON")
    args = parser.parse_args(argv)

    try:
        result: RetrievalResult = retrieve(args.question, fund_slug=args.fund)
    except GrowwChatbotError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(build_debug_record(result), ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    print(f"query_hash : {result.query_hash}")
    print(
        f"filter     : fund={result.fund_slug or '-'}"
        f"  sections={', '.join(section.value for section in result.sections) or '-'}"
    )
    if result.guard:
        print(f"guard      : {result.guard}")
    print(f"threshold  : {result.threshold:.2f}")
    print(f"top_k      : {result.top_k}   candidates={len(result.candidates)}"
          f"   survivors={len(result.chunks)}   reason={result.reason or '-'}")
    print(f"latency_ms : {result.retrieval_ms:.2f}")
    _print_rows("Top candidates", result.candidates)
    _print_rows("Survivors", result.chunks)
    print("\nDebug artifact: data/processed/retrieval_debug.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
