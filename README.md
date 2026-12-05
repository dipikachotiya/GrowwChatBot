# GrowwChatbot

**Facts-only HDFC Mutual Fund FAQ assistant over five allowlisted Groww pages.**

Every answer is at most three sentences, carries exactly one source link, and ends with a “Last updated from sources” date. Advice, comparisons, performance claims, and PII are refused by deterministic guardrails.

- Product requirements: [`PRD.md`](PRD.md)
- Architecture: [`architecture.md`](architecture.md)
- Phase-by-phase build plan: [`Implementation.md`](Implementation.md)
- Original brief: [`Problemstatement.txt`](Problemstatement.txt)

---

## Build status

| Phase | Stage | Status |
|---|---|---|
| **P0** | Scaffold, config/allowlist, schemas, health API, Vite shell | ✅ Complete |
| **P1** | Loading + cleaning (`data/raw`, `pages.jsonl`) | ✅ Complete |
| **P2** | Chunking (`chunks.jsonl`, `chunks_report.json`) | ✅ Complete |
| **P3** | Embedding + Chroma index (`embeddings.npy`, `backend/chroma`) | ✅ Complete |
| **P4** | Retrieval (**hard gate before P5**) | ✅ Complete |
| **P5** | Guardrails, generation, validator, JSON/SSE API, golden-set eval | ✅ Complete; live Groq gate passed |
| **P6** | Frontend chat UI: SSE stream, source cards, stage trace, a11y/mobile | ✅ Complete |
| **P7** | Hardening, latency warm-up, failure drills, demo rehearsal | ✅ Complete; clean-checkout timing + video still open |

P1 caches the five allowlisted pages and writes `data/processed/pages.jsonl` (5 records, 39 sections). P2 turns those sections into `data/processed/chunks.jsonl` (43 chunks) plus `chunks_report.json`. P3 embeds them into `data/processed/embeddings.npy` (43 × 384, normalized) and loads the `hdfc_mf_v1` Chroma collection. P4 adds the retriever — closed-corpus guard, section routing, fund/section filters, threshold, dedupe, MMR-lite, top-4 — plus a 15-question retrieval eval; recall@4 is 1.000 and warm p95 is 14.9 ms (9.1 ms on a quiet run). P5 adds the deterministic PII/injection/intent/fund gates, Groq generation with a parser/retry/extractive fallback, the citation/length/grounding validator, JSON + SSE chat endpoints, and a 37-item golden set. The offline eval and the live Groq eval both pass 25/25 facts and 12/12 refusals with 100% citation/length/grounding. P6 replaces the shell with the full chat UI: SSE typewriter, source card + last-updated date, collapsible stage trace, stop/retry, markdown-lite with an allowlisted-link guard, and a responsive accessible layout (Lighthouse 1.0/1.0/1.0). P7 warms MiniLM + Chroma in the FastAPI lifespan (37.3 s once, logged), reuses one keep-alive Groq client, archives a 20-request latency profile (offline p95 214.45 ms; live p95 371.86 ms, refusal p95 0.69 ms), passes 11/11 failure drills, audits secrets/PII/XSS/CORS/admin, and rehearses the demo twice with screenshots.

---

## Prerequisites

- Python 3.11+ (tested with 3.12.3)
- Node 20+ (tested with 26.13.1)
- A Groq API key **before P5**; P0–P4 run without it
- ~500 MB disk for the app; the embedding/Chroma wheels add more on first install

---

## Quick start

### 1. Backend

```powershell
cd GrowwChatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # if .env does not exist
uvicorn app.main:app --app-dir backend --reload --port 8000
```

Check it:

```powershell
curl.exe http://localhost:8000/api/health
```

Expected response after the P3 build:

```json
{
  "status": "ok",
  "model_loaded": false,
  "collection_count": 43,
  "llm_reachable": false,
  "corpus_docs": 5,
  "version": "0.1.0"
}
```

`model_loaded` stays `false` until the first embed in that process; health does not force-load the model. `llm_reachable` stays `false` until P5.

Interactive API docs: <http://localhost:8000/docs>

### 2. Build the corpus (P1)

```powershell
# first run: fetch the five allowlisted pages and cache the HTML
python backend/scripts/build_index.py --stage pages --refresh

# offline/demo run: reuse data/raw, never touch the network
python backend/scripts/build_index.py --stage pages
```

Expected output:

```text
pages.jsonl -> ...\data\processed\pages.jsonl
doc_id           sections    chars  nav_date
hdfc_amc                2     3037  -
hdfc_elss              10     1355  2026-12-02
hdfc_flexi_cap          9     1367  2026-12-02
hdfc_large_cap          9     1337  2026-12-02
hdfc_mid_cap            9     1319  2026-12-02
total                  39     8415
```

`data/raw/<doc_id>.html` + `.meta.json` preserve the fetch date; `pages.jsonl` is the cleaned, section-labeled artifact.

### 3. Chunk the corpus (P2)

```powershell
# reads pages.jsonl; no network
python backend/scripts/build_index.py --stage chunks
```

Expected output:

```text
chunks.jsonl -> ...\data\processed\chunks.jsonl
chunks_report.json -> ...\data\processed\chunks_report.json
doc_id            chunks
hdfc_amc               6
hdfc_elss             10
hdfc_flexi_cap         9
hdfc_large_cap         9
hdfc_mid_cap           9
total                 43
tokens min=25 max=217 duplicates_removed=0 tokenizer=minilm
warning: chunk_count_below_estimate: 43 < 60
```

43 chunks is inside the hard **40–150** gate. The 60–100 estimate assumed a larger corpus; after chrome removal the five pages hold 39 short sections (8,415 chars), and section-first chunking deliberately keeps short sections whole instead of fragmenting facts.

### 4. Embed and index (P3)

```powershell
# embed chunks (CPU MiniLM; cached under models/)
python backend/scripts/build_index.py --stage embed

# load Chroma with explicit vectors; --rebuild removes stale ids
python backend/scripts/build_index.py --stage index --rebuild

# or run the whole pipeline from cached HTML
python backend/scripts/build_index.py --stage all --rebuild
```

Expected output:

```text
embeddings.npy -> ...\data\processed\embeddings.npy
embedding_ids.json -> ...\data\processed\embedding_ids.json
vectors 43 x 384 dtype=float32 norms min=1.000000 max=1.000000
...
collection=hdfc_mf_v1 count=43
self_retrieval=1.000 (10/10)
```

The model is cached under `models/`; after the first online run, the whole pipeline works offline. Chroma lives in `backend/chroma/` and always receives explicit vectors, so its default ONNX embedder is never downloaded.

### 5. Inspect retrieval (P4)

```powershell
# single question: top-8 candidates + survivors; writes data/processed/retrieval_debug.json
python backend/scripts/inspect_retrieval.py --question "exit load of HDFC ELSS"

# fund filter: every returned hit must have fund_slug=hdfc_mid_cap
python backend/scripts/inspect_retrieval.py --question "exit load" --fund hdfc_mid_cap

# retrieval-only eval: recall@1/4, MRR, routing, negatives, latency
python eval/run_eval.py --retrieval-only
```

Expected shape:

```text
filter     : fund=-  sections=exit_load
threshold  : 0.30
top_k      : 8   candidates=4   survivors=1   reason=-
     1  0.5034  hdfc_elss::exit_load::0  exit_load  hdfc_elss  Exit load: Nil...
```

The eval writes `eval/retrieval_report.json`; the tuning rationale is in
[`eval/retrieval_tuning.md`](eval/retrieval_tuning.md). The debug artifact stores
only the query hash, filters, ids/scores, and latency — never the raw question.

### 6. Chat API and P5 eval

Start the backend (step 1), then call the API directly or use `/docs`:

```powershell
curl -X POST http://127.0.0.1:8000/api/chat `
  -H "Content-Type: application/json" `
  -d '{"message":"What is the exit load of HDFC Large Cap Fund?"}'
```

With `GROQ_API_KEY` set, answers come from `qwen/qwen3.8-27b` (fallback `openai/gpt-oss-20b`). Without a key, the offline path exercises the same gates, retrieval, validator, citation, and templates with extractive generation:

```powershell
python eval/run_eval.py --offline   # deterministic, no key
python eval/run_eval.py             # live Groq run; exits 2 without a key
python eval/run_eval.py --limit 5   # quick subset; thresholds not enforced
```

The gate requires ≥24/25 facts, 12/12 refusals, 100% citation/length/grounding, p95 < 4 s, and zero PII leakage. Both runs write `eval/report.json` with per-item causes and no raw questions.

For streaming, `POST /api/chat/stream` returns SSE events in order: `stage` (×5) → exact word-sized token chunks → `citation` → `done`. Concatenating the token chunks reproduces `done.answer` exactly.

### 7. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The P6 UI has the welcome copy and three PRD chips, a streaming assistant thread, one source card with the last-updated date, a collapsible “Demo pipeline trace”, stop/retry controls, and a facts-only disclaimer. Refusals use neutral info styling. The session id lives in `sessionStorage`; refresh starts a clean slate.

The Vite dev server proxies `/api` to `http://127.0.0.1:8000`. Production builds read `VITE_API_BASE_URL`; the Groq key never enters the frontend bundle.

### 8. P7 hardening checks

```powershell
python eval/run_eval.py --offline         # deterministic golden gate → eval/report.json
python eval/run_eval.py --retrieval-only  # recall@1/4 + MRR → eval/retrieval_report.json
python eval/latency_profile.py --offline  # 20-request warm profile → eval/latency_report.json
python eval/failure_drills.py             # 10 in-process drills → eval/failure_drills.md
```

The drills mock the Groq/Chroma/model boundaries, so they run without a key. The UI
network-down drill, rendering-safety probe, and the twice-run seven-step demo are recorded in
[`eval/demo_rehearsal.md`](eval/demo_rehearsal.md) with screenshots under `eval/screenshots/`.
Security and privacy checks are in [`eval/security_audit.md`](eval/security_audit.md).

The API warms MiniLM and Chroma during startup (one 37.3 s cost on this OneDrive-hosted copy),
logs `warmup_complete` with `model_load_ms`, and reuses a single keep-alive Groq client per
event loop. Warm-up is best-effort: if the cached model is missing, the API still starts and
chat returns the `error` template with the “run the build once online” guidance.

---

## API (P0–P5)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness, corpus count, cached LLM reachability probe |
| `GET` | `/api/corpus` | The five allowlisted documents with chunk counts/fetched dates |
| `POST` | `/api/chat` | Guarded answer: ≤3 sentences, one trusted citation, last-updated date |
| `POST` | `/api/chat/stream` | Same contract over SSE: stages → tokens → citation → done |
| `POST` | `/api/admin/reindex` | 404 unless `ENABLE_ADMIN=true` and the caller is local |
| `GET` | `/docs` | OpenAPI UI |

Refusals still return HTTP 200 with `refused=true` and a `refusal_reason`; validation errors are 422, upstream LLM failures are 503, and unexpected errors are 500.

---

## Tests

```powershell
python -m pytest backend/tests -q
```

P0–P7 cover:

- corpus has exactly five documents and all five roles
- a sixth document, non-Groww host, query string, or duplicate role is rejected
- only the five exact URLs pass `is_allowed_url`
- schemas accept a valid chunk/response and reject blank/oversized requests
- health, corpus, root, and hidden-admin endpoints respond correctly
- loader: cache hit never calls the network; offline build reads all five pages
- loader: off-allowlist redirect, robots disallow, and a short/JS-only body fail without writing
- loader: refresh writes HTML + `.meta.json` with `fetched_at` in `+05:30`
- cleaner: all five fixtures yield their required sections (ELSS also `lock_in`)
- cleaner: chrome strings, zero-width chars, and bare table cells are absent
- cleaner: `nav_date` is parsed for schemes and `None` for the AMC page
- chunker: a short section yields exactly one chunk with `ordinal=0`; long prose splits with overlap
- chunker: every chunk is ≤220 tokens; `embed_text` starts with `Fund: ` and contains `| Section: `
- chunker: table groups keep the header line and never split a row; small tables stay whole
- chunker: IDs are unique, match `<fund_slug>::<section>::<ordinal>`, and rebuilds are byte-identical
- chunker: the real corpus covers every required section and every URL is allowlisted
- embedder: `(n, 384)` float32, unit norms, deterministic; rejects empty/blank/wrong-dimension input
- embedder: the real cached MiniLM model is exercised when present; the test skips otherwise
- indexer: 3 chunks → count 3; upserting the same IDs stays at 3; rebuild removes stale IDs
- indexer: metadata round-trips (`nav_date=None` → `""`); a fund filter returns only that fund
- indexer: explicit-vector query returns the expected ID; self-retrieval is 100% on sampled chunks
- indexer: versioned collection names create separate collections
- retriever: section routing priority/exclusions; guard returns `no_hits` without querying Chroma
- retriever: fund/section metadata filters; threshold, dedupe, MMR-lite, and top-4 selection
- retriever: empty reasons, debug privacy (no raw question), and warm p95 < 50 ms
- retrieval eval: 15 seed questions + 3 negatives; recall@1/@4 1.000, MRR 1.000, routing 1.000
- guardrails: PAN/Aadhaar/email/phone/OTP/address detection and redaction; NFKC/zero-width evasion; PII and injection short-circuit before embedding
- intent: advice/comparison/performance/PII/injection/fact classification; fund resolution by alias, fuzzy match, ambiguity, and second-fund comparison
- templates: the exact refusal, not-covered, ambiguous-fund, and five-page coverage strings
- session: keys are `sha256(session_id)`, TTL 1800 s, stores only `last_fund` after a successful factual answer
- generator: JSON → regex → plain parsing, one retry, model fallback, timeout handling, and no model-supplied URLs
- answer assembly: trusted citation only, extractive fallback, and coverage/not-covered paths
- validator: citation allowlist, unknown chunk ids, ≤3 sentences, forbidden content, number grounding, PII echo repair
- pipeline: refusal short-circuit, coverage, ambiguous fund, regeneration/deflection/escalation, stage timings, session persistence
- API: JSON contract, SSE ordering (`stage` → tokens → `citation` → `done`), token concatenation equals `done.answer`, 422/503/500 payloads
- admin: 404 unless enabled + local; health LLM probe uses a cached 2 s `GET /models`
- golden set: 25 fact + 12 adversarial integrity checks; trusted citations; values present in the expected chunks
- offline golden eval: facts 25/25, refusals 12/12, citation/length/grounding 37/37, p95 250.4 ms, leakage 0
- warm-up: model load → probe embed → Chroma count; a missing model returns an actionable error without crashing the app
- generator: one shared keep-alive `AsyncClient` per event loop, closed on shutdown

Full suite: **275 passed** (20 P0 + 50 P1 + 12 P2 + 20 P3 + 41 P4 + 48 P5a + 32 P5b + 27 P5c + 16 P5d + 6 P5e + 3 P7).

Frontend checks:

```powershell
cd frontend
npm run typecheck
npm run build
```

---

## Configuration

`.env` (repo root) is gitignored. `.env.example` documents every key.

| Variable | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` | empty in `.env.example` | Required for live generation; local value stays in gitignored `.env` |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Preview model; fallback is configured |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-20b` | Used after a retry failure |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | 384-d |
| `DATA_DIR` | `data` | Resolved against the repo root |
| `CHROMA_PATH` | `backend/chroma` | Resolved against the repo root |
| `MODEL_CACHE_DIR` | `models` | Offline model cache |
| `RETRIEVAL_MIN_SCORE` | `0.30` | Chosen in P4; see `eval/retrieval_tuning.md` |
| `ENABLE_ADMIN` | `false` | `/api/admin/reindex` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated demo origins |
| `WARMUP_ON_STARTUP` | `true` | Loads MiniLM + opens Chroma in the lifespan; tests set `false` |
| `LOG_LEVEL` | `INFO` | JSON logs via structlog |

The allowlist is **not** in the prompt. It lives in [`config/corpus.yaml`](config/corpus.yaml) and is enforced by `backend/app/config.py` at startup and by `is_allowed_url` for citations.

---

## Project layout

```
GrowwChatbot/
├─ config/
│  ├─ corpus.yaml              # the only allowlist
│  └─ aliases.yaml             # fund aliases for P5
├─ data/                       # generated artifacts + retrieval debug (gitignored)
├─ backend/
│  ├─ app/
│  │  ├─ main.py               # FastAPI app + lifespan
│  │  ├─ warmup.py             # P7 startup model/Chroma warm-up
│  │  ├─ config.py             # settings + corpus validation
│  │  ├─ errors.py             # domain errors
│  │  ├─ logging.py            # structlog JSON
│  │  ├─ api/routes_chat.py    # /api/chat + SSE
│  │  ├─ api/routes_meta.py    # health, corpus, admin
│  │  ├─ models/schemas.py     # Pydantic contracts
│  │  ├─ rag/                  # P1–P5 stages
│  │  └─ guardrails/           # P5
│  ├─ scripts/                 # build_index.py + inspect_retrieval.py
│  └─ tests/
├─ eval/                       # retrieval + golden eval, P7 drills/latency/audit/screenshots
├─ frontend/                   # Vite + React 18 + TS + Tailwind
└─ models/                     # cached embedding model (P3)
```

---

## P0 definition of done

- [x] `GET /api/health` returns 200 with `corpus_docs: 5`
- [x] `GET /api/corpus` lists the five allowlisted documents
- [x] a sixth URL / non-Groww host is rejected in code and tests
- [x] Pydantic contracts for pages, chunks, requests, responses, citations
- [x] structured JSON logging
- [x] Vite React shell renders header, welcome copy, chips, disabled composer, disclaimer
- [x] backend tests pass; frontend typecheck/build pass
- [x] README documents setup, endpoints, tests, and the phase plan

## P1 definition of done

- [x] exactly 5 cached HTML files + 5 `.meta.json` sidecars in `data/raw/`
- [x] `pages.jsonl` has 5 lines, sorted by `doc_id`, one per allowlisted page
- [x] every scheme page has its 9 required sections; ELSS also has `lock_in`; AMC has both AMC sections
- [x] scheme pages have a parsed `nav_date`; every page has `fetched_at` with `+05:30`
- [x] chrome strings (holdings, returns/rankings, compare, calculator) are absent
- [x] re-running without `--refresh` succeeds from cache with the network blocked
- [x] `test_loader.py` + `test_cleaner.py` pass offline (50 tests)

## P2 definition of done

- [x] `chunks.jsonl` has 43 chunks (hard gate 40–150; below the 60–100 estimate, see limitations)
- [x] every chunk is ≤220 tokens (max 217, min 25)
- [x] every chunk has `chunk_id`, `fund_slug`, `section`, `url`, and `fetched_at`
- [x] re-run produces identical IDs and a byte-identical file (`SHA256 99EC6C0D…76FA9`)
- [x] required sections present per scheme; ELSS has `lock_in`; AMC has `amc_profile` + `scheme_list`
- [x] table chunk (`hdfc_amc::scheme_list::0`) and long-prose chunk (`hdfc_elss::overview::0`) spot-checked
- [x] `test_chunker.py` passes (12 tests); full suite 82 passed

## P3 definition of done

- [x] `embeddings.npy` is `(43, 384)` float32; norms 0.99999994–1.00000012
- [x] `embedding_ids.json` has 43 IDs and matches `chunks.jsonl` order
- [x] Chroma `hdfc_mf_v1` count is 43; `fund_slug=hdfc_elss` filter returns 10
- [x] rebuild twice → same 43 IDs; incremental upsert stays at 43
- [x] self-retrieval is 10/10 (100%) on sampled chunks
- [x] no ONNX files under `backend/chroma/` or `models/`
- [x] `test_embedder.py` + `test_indexer.py` pass (20 tests); full suite 102 passed

## P4 definition of done

- [x] six gate queries return the expected top-1 chunk or `no_hits` for SBI
- [x] fund filter: “exit load” + `hdfc_mid_cap` returns only `hdfc_mid_cap` hits
- [x] retrieval eval: 15 questions + 3 negatives; recall@4 1.000, MRR 1.000, routing 1.000
- [x] warm repeated-query p95 14.9 ms over 20 runs (< 50 ms; 9.1 ms on a quiet run)
- [x] `data/processed/retrieval_debug.json` + `data/processed/debug/<hash>.json` written without the raw question
- [x] empty result returns `reason="no_hits"` / `"low_score"`, never an exception
- [x] no generation code used; P5 is unblocked
- [x] `test_retriever.py` passes (41 tests); full suite 143 passed

## P5 definition of done

- [x] PII and injection short-circuit before embedding in <5 ms
- [x] advice/comparison/performance/PII/injection use the exact refusal templates; not-covered and ambiguity are not marked `refused`
- [x] every answer is ≤3 sentences with exactly one allowlisted citation and a last-updated date
- [x] validator checks citations, unknown chunk ids, forbidden content, number grounding, and PII echo
- [x] JSON + SSE chat endpoints; all five `stage` events precede tokens, and token chunks concatenate exactly to `done.answer`
- [x] offline golden eval: 25/25 facts, 12/12 refusals, 37/37 citation/length/grounding, p95 234.2 ms at P5e (P7 refresh 250.4 ms), leakage 0
- [x] golden-set and P5 guardrail/API tests pass; full suite 272 passed
- [x] live Groq golden eval: 25/25 facts, 12/12 refusals, 37/37 citation/length/grounding, p95 1419.7 ms, leakage 0

## P6 definition of done

- [x] welcome headline, subline, three exact PRD chips, facts-only note
- [x] SSE parser handles `stage` → `token` → `citation` → `done`; tokens concatenate to the final answer
- [x] one source card per answer with allowlisted link, domain, truncated URL, and `Last updated from sources: YYYY-MM-DD`
- [x] refusals use neutral info styling; PII is never echoed or stored
- [x] collapsible stage trace shows real ms, retrieved chunks, model, request id, and total
- [x] stop aborts, input re-enables, and retry resends the same question
- [x] markdown-lite with `skipHtml`; off-allowlist links render inert
- [x] keyboard-operable controls, visible focus, 375 px layout with zero horizontal overflow
- [x] Lighthouse: accessibility 1.0, best practices 1.0, SEO 1.0; no console errors
- [x] `npm run build` clean; no Groq key or secret in `dist`
- [ ] 60-second demo recording (not recorded; browser screenshots are archived instead)

## P7 definition of done

- [x] offline golden gate archived: 25/25 facts, 12/12 refusals, 37/37 citation/length/grounding, p95 250.4 ms, leakage 0
- [x] retrieval report archived: recall@1 1.000, recall@4 1.000, MRR 1.000
- [x] 20-request warm latency profile: offline p50 0.58 ms, p95 214.45 ms, refusal p95 2.56 ms; live p50 0.31 ms, p95 371.86 ms, refusal p95 0.69 ms
- [x] 11/11 failure drills pass (10 in-process + UI network-down with retry)
- [x] security/privacy audit pass; `npm audit --omit=dev` 0 vulnerabilities; `pip check` clean
- [x] startup warm-up logs `warmup_complete`; one keep-alive Groq client per event loop
- [x] seven-step demo rehearsed twice; screenshots and notes archived
- [x] debug probe dumps removed; reports archived under `eval/`
- [x] live Groq golden eval + live latency profile: facts 25/25, refusals 12/12, p95 1419.7 ms; 20-request p95 371.86 ms, refusal p95 0.69 ms
- [ ] clean-checkout setup timed end to end (commands exercised on this machine; not timed from scratch)

---

## Troubleshooting

| Symptom | Check / fix |
|---|---|
| First answer slow or `warmup_complete` missing | Confirm `WARMUP_ON_STARTUP=true`; the first run needs the MiniLM cache. Run the embed stage once online; warm-up is best-effort and the API still starts without it. |
| Health shows `collection_count: 0` | Rebuild the index: `python backend/scripts/build_index.py --stage all --rebuild`. The UI shows a setup banner; chat returns the not-covered/AMC template. |
| Groq 429 / timeout / `llm_reachable: false` | Generation retries once, switches to the fallback model, then the extractive answer. Check `GROQ_API_KEY`, `GROQ_MODEL`, and outbound access to `api.groq.com`. |
| Build fails with `ExtractionError ... missing required sections` | Groww markup drifted. The error names the doc and section; inspect `data/raw/<doc>.html`, update the selector in `app/rag/cleaner.py`, and add a fixture test. |
| Port 8000 or 5173 already in use | Stop the listener (`Get-NetTCPConnection -LocalPort 8000`), or run uvicorn on another port and update the Vite proxy. |
| Browser shows “Can't reach the answer service” | The API is down or blocked; restart uvicorn, wait for `/api/health`, then click **Try again**. A 5xx shows “temporarily unavailable” with the same retry. |
| CORS error from `127.0.0.1:5173` | Use `http://localhost:5173`, or add the origin to `CORS_ORIGINS` and restart. |
| A valid scheme question gets refused | Check the fund alias in `config/aliases.yaml` and `RETRIEVAL_MIN_SCORE`; run `python eval/run_eval.py --retrieval-only` to inspect routing. |

---

## Known limitations

- Live Groq generation is configured in the gitignored `.env`. The 2026-12-05 live gate passed: 25/25 facts, 12/12 refusals, 37/37 citation/length/grounding, p95 1419.7 ms, leakage 0. The live 20-request profile passed on the rerun (p95 371.86 ms, refusal p95 0.69 ms). Without a key, `python eval/run_eval.py` exits 2 and the offline extractive path remains available.
- The first request in a fresh backend process used to pay a one-time MiniLM load (~32 s cold on this OneDrive copy). P7 startup warm-up now absorbs it: the observed startup was 37.3 s total (31.9 s model + 5.1 s Chroma + probe query), and the first user request is warm. The per-question MiniLM forward pass remains.
- `/api/health` reports `collection_count: 43` after the P3 build; `model_loaded` becomes true after the startup warm-up (or the first embed when `WARMUP_ON_STARTUP=false`), and `llm_reachable` reflects the cached probe (false offline).
- `/api/admin/reindex` returns 404 by default; enabling it requires `ENABLE_ADMIN=true` and a local caller.
- P1–P7 have created `data/raw/`, `pages.jsonl`, `chunks.jsonl`, `embeddings.npy`, `backend/chroma/`, retrieval debug artifacts, and the `eval/` reports; the temporary P1 probe dumps/scripts were removed at the freeze.
- Chunk count is 43, below the 60–100 estimate: the cleaned corpus has 39 short sections, and section-first chunking keeps each section whole rather than fragmenting facts.
- Statement-download help is not covered by the five pages (PRD R1); the API returns the not-covered template with the AMC link.
- Warm repeated-query p95 was 14.9 ms at P4 (9.1 ms on a quiet run; P7 refresh 21.2 ms), but a new question with the model loaded measured p50 76.1 / p95 85.1 ms under load (52.6 / 57.5 ms on a quiet run) on this 4-vCPU machine; P7 startup warm-up absorbs the first-query initialization, not the per-question MiniLM forward pass.
- No 60-second video was recorded; `eval/demo_rehearsal.md` plus five screenshots in `eval/screenshots/` are the demo evidence.
- `pip-audit` is not installed in the project venv; `npm audit --omit=dev` reports 0 vulnerabilities and `pip check` reports no broken requirements.
- There is no Content-Security-Policy header; XSS safety relies on React escaping, `skipHtml`, and the exact-link allowlist. Add CSP at a reverse proxy for a public deployment.
- The README runbook was exercised on this machine; a clean-checkout setup was not timed end to end, so the <15-minute gate is unverified.
