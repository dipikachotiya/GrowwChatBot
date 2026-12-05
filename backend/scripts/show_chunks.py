"""Print the P2 chunk artifact for manual inspection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    report = json.loads((PROCESSED / "chunks_report.json").read_text(encoding="utf-8"))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n" + "=" * 100)
    for index, line in enumerate((PROCESSED / "chunks.jsonl").read_text(encoding="utf-8").splitlines()):
        if limit and index >= limit:
            break
        chunk = json.loads(line)
        print(
            f"\n[{chunk['chunk_id']}] tokens={chunk['token_estimate']} chars={chunk['char_count']}"
            f" section={chunk['section']} title={chunk['section_title']}"
        )
        print(chunk["text"])
        print("EMBED:", chunk["embed_text"][:220])
    return 0


if __name__ == "__main__":
    sys.exit(main())
