import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
for line in (root / "data" / "processed" / "pages.jsonl").read_text(encoding="utf-8").splitlines():
    record = json.loads(line)
    print("=" * 20, record["doc_id"], record["nav_date"], "=" * 20)
    for section in record["sections"]:
        print(f"[{section['section']}] {section['text']}")
    print()
