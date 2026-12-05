# P7 failure drills

- Generated: 2026-12-05T02:02:47Z
- Environment: local corpus, mocked Groq boundary, offline extractive fallback
- Command: `.venv\Scripts\python.exe eval\failure_drills.py` (each row is the injected fault)
- Result: **11/11 drills pass** (10 in-process + 1 browser)

| # | Drill | How | Observed | Result |
|---|---|---|---|---|
| 1 | Groq 429 | Scripted 429, 429, 200 across primary/fallback; then all attempts fail | calls=['primary', 'primary', 'fallback']; model_used=fallback; all-fail endpoint=error template | PASS |
| 2 | Groq timeout | Scripted httpx.ReadTimeout on every attempt; full pipeline call | attempts=3; error='generation failed after fallback'; fallback answer='HDFC Flexi Cap Fund Direct Plan Growth has an expense ratio of 0.74%.'; no traceback=True | PASS |
| 3 | Invalid JSON | Mock prose response instead of the JSON object | parse_mode=plain; answer='HDFC Flexi Cap Fund Direct Plan Growth has an expense ratio of 0.74%.'; validator=accept; used=['hdfc_flexi_cap::expense_ratio::0'] | PASS |
| 4 | Low score | RETRIEVAL_MIN_SCORE=0.99 for one request | reason=not_covered; refused=False; citation=https://groww.in/mutual-funds/amc/hdfc-mutual-funds; generation_ms=0.0 | PASS |
| 5 | Wrong fund | Mock generation cites ELSS 1.18% while retrieval context is Flexi Cap | generation_calls=2; final='HDFC Flexi Cap Fund Direct Plan Growth has an expense ratio of 0.74%.'; citation=https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth | PASS |
| 6 | Markup drift | Remove the exit-load container from the cached ELSS HTML | ExtractionError="hdfc_elss: missing required sections ['exit_load']" | PASS |
| 7 | Empty index | Point CHROMA_PATH at a fresh temp directory | collection_count=0; reason=not_covered; citation=https://groww.in/mutual-funds/amc/hdfc-mutual-funds | PASS |
| 8 | Model missing | Mock the embedder load as missing + offline | warmup_ok=False; error='could not load sentence-transformers/all-MiniLM-L6-v2; run the build once online to populate models'; chat reason=error | PASS |
| 9 | PII in question | Fake PAN through a separate process; scan stdout+stderr | reason=pii; retrieval_ms=0.0; refused=True; raw PII in output=False | PASS |
| 10 | Admin disabled | POST /api/admin/reindex with ENABLE_ADMIN unset | HTTP 404 | PASS |

## UI network drill

| Drill | How | Observed | Result |
|---|---|---|---|
| Network down (UI) | Stop the API listener, send a message, click Try again after restart | Error card with a friendly retry (fetch failure copy also verified via a mocked TypeError); retry returned `0.74%` with the Flexi Cap source | PASS |

## Notes

- Drill 1 proves retry → fallback model; when every attempt fails the API returns the `error` template.
- Drill 2 uses `httpx.ReadTimeout` three times; the user-facing answer never contains a stack trace or exception name.
- Drill 3 accepts a prose response through the plain-text parser and keeps the top chunk's citation.
- Drill 5 regenerates once, then falls back to the grounded extractive answer, so the ELSS number never reaches the user.
- Drills 1–10 run with `WARMUP_ON_STARTUP=false` so unit startup stays fast; the live server warms MiniLM and Chroma in the P7 lifespan.
