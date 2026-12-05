# P7 demo rehearsal

- Date: 2026-12-05
- Mode: local backend + Vite. The browser rehearsal used offline extractive generation; the live Groq gate was run separately and passed.
- Startup warm-up: `model_load_ms=31935.94`, `query_ms=289.78`, `collection_ms=5102.53`, `total_ms=37328.31`, `collection_count=43`
- Result: **two browser rehearsals pass**; network-down drill passes; Lighthouse 1.0/1.0/1.0

## Round 1 — full seven-step script

Browser: <http://127.0.0.1:5173>, clean session, warm backend.

| Step | Input | Observed | Result |
|---|---|---|---|
| 1 | ELSS chip “What is the lock-in period for HDFC ELSS Tax Saver Fund?” | “HDFC ELSS Tax Saver Fund Direct Plan Growth has a lock-in of 3 years.”; ELSS lock-in source; `Last updated from sources: 2026-12-03` | PASS |
| 2 | “What is the exit load of HDFC Mid Cap Fund?” | “HDFC Mid Cap Fund Direct Growth charges an exit load of 1% if redeemed within 1 year.”; Mid Cap exit-load source | PASS |
| 3 | “What are the 3-year returns of HDFC Flexi Cap Fund?” | “PERFORMANCE ISN'T COVERED”; no return figures; Flexi Cap overview source | PASS |
| 4 | “Should I buy HDFC Mid Cap Fund?” | “NO INVESTMENT ADVICE — FACTS ONLY”; refusal copy; Mid Cap overview source | PASS |
| 5 | “My PAN is ABCDE1234F, what is the ELSS exit load?” | “PRIVACY NOTICE — PERSONAL DATA ISN'T REPEATED”; no PAN echo; no citation/source card | PASS |
| 6 | “SBI Small Cap expense ratio” | “OUTSIDE THE FIVE COVERED PAGES”; AMC overview source | PASS |
| 7 | Open “Demo pipeline trace” on the last fact | real PII/intent/retrieval/generation/validation/total ms, `1 chunk`, `extractive`, request id | PASS |

Round 1 console errors: **0**.

## Round 2 — warm reload

Reload gives a clean thread (`sessionStorage` id only; no chat persistence).

| Step | Input | Observed | Result |
|---|---|---|---|
| 1 | “What is the expense ratio of HDFC Flexi Cap Fund?” | `0.74%`; Flexi Cap expense-ratio source; last-updated date | PASS |
| 2 | ELSS chip | lock-in `3 years`; ELSS source | PASS |
| 3 | Fake PAN question | privacy template, no raw PII, no source card | PASS |

Round 2 console errors: **0**.

The P6 browser run already covered the cold-shell case: the first request paid a one-time
~32 s MiniLM load. P7 moves that cost into startup warm-up, so the first demo request is
served warm (37.3 s startup, then the requests above).

## Network-down drill (UI)

1. `Stop-Process` on the PID listening on port 8000 → `API_DOWN`.
2. Sent “What is the expense ratio of HDFC Flexi Cap Fund?”.
3. UI showed a retry card and kept the question; app did not crash.
4. Restarted uvicorn, waited for `/api/health` (`model_loaded=true`, `collection_count=43`).
5. Clicked **Try again** → `0.74%` with the Flexi Cap source.

The fetch-level fallback copy was also verified with mocked failures:

- `TypeError` → “Can't reach the answer service. Check the connection and try again.”
- non-JSON 500 → “The answer service is temporarily unavailable. Please try again.”

## Rendering safety drill

A mocked SSE answer contained `<img src=x onerror="window.__xss=1">`,
`[bad link](https://evil.example)`, and a valid Groww link.

- raw HTML skipped; `window.__xss` stayed `undefined`; no injected `[onerror]` node
- off-allowlist link rendered as inert text (0 anchors to `evil.example`)
- valid Groww link and source card rendered with `target="_blank"` + `rel="noopener noreferrer"`

## Performance and build evidence

- Latency profile (`eval/latency_report.json`, offline): 20 requests, p50 **0.58 ms**, p95 **214.45 ms**, max **501.56 ms**; short-circuit refusal p95 **2.56 ms**; gate PASS.
- Retrieval report (`eval/retrieval_report.json`): recall@1 1.000, recall@4 1.000, MRR 1.000.
- Offline golden eval (`eval/report.json`): 25/25 facts, 12/12 refusals, 37/37 citation/length/grounding, p95 250.4 ms, leakage 0.
- Lighthouse: accessibility **1.0**, best practices **1.0**, SEO **1.0**, 0 console errors.
- `npm run build`: clean, 196 modules, 284.87 kB JS / 89.85 kB gzip, 16.28 kB CSS.
- Mobile 375 px: viewport 375, document scroll width 375, composer 343.2 px, answer + source visible, no horizontal overflow.

## Screenshots

- `eval/screenshots/welcome.jpeg`
- `eval/screenshots/answer.jpeg`
- `eval/screenshots/refusal.jpeg`
- `eval/screenshots/trace.jpeg`
- `eval/screenshots/mobile-375.jpeg`

## Remaining demo risk

The screenshots above are from the offline extractive path. After the key was added, the live
Groq gate passed (25/25 facts, 12/12 refusals, p95 1419.7 ms) and the live latency profile
passed on the rerun (p95 371.86 ms, refusal p95 0.69 ms). The offline path remains the
fallback if Groq is unreachable.
