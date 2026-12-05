# P7 security & privacy audit

- Date: 2026-12-05
- Scope: repository, backend logs, API CORS/admin gates, frontend rendering, dependency audits
- Verdict: **pass**; no secrets or PII exposed, XSS/off-allowlist links inert, admin hidden

## 1. Secrets

| Check | Command | Observed | Result |
|---|---|---|---|
| Groq key references | `Select-String -Pattern GROQ_API_KEY` | the local key lives only in gitignored `.env`; `.env.example`, source, docs, tests, and `eval/report.json` contain the variable name or an empty placeholder, never the key | PASS |
| Real-looking keys | `Select-String -Pattern 'sk-[A-Za-z0-9]{16,}'` | no matches | PASS |
| Frontend bundle | scan `frontend/dist/assets/*` for `gsk_`, `GROQ_API_KEY`, `GROQ_MODEL` | no matches | PASS |
| Ignored files | read `.gitignore` | `.env`, `data/`, `backend/chroma/`, `models/`, `node_modules/`, `dist/`, caches are ignored | PASS |

`GROQ_API_KEY` is read only through `app.config.Settings` (`SecretStr`) and sent only to
`https://api.groq.com/openai/v1`. The browser never receives it.

## 2. PII

| Check | Command | Observed | Result |
|---|---|---|---|
| PAN short-circuit | `eval/failure_drills.py` drill 9 (separate process) | `reason=pii`, `retrieval_ms=0.0`, `refused=true`, raw PAN absent from stdout+stderr | PASS |
| Live log sample | ask “My PAN is ABCDE1234F…” against the running API | log event `pii_detected` contains only `types=["pan"]`; no question text | PASS |
| Stored PII | session store + debug artifacts | sessions store only the last fund slug; debug files store query hashes, ids, and scores | PASS |
| PII echo | validator `privacy_template` path | model-emitted PII is replaced by the privacy template; covered by `test_pipeline.py` | PASS |

## 3. API surface

| Check | Command | Observed | Result |
|---|---|---|---|
| CORS | `CORS_ORIGINS` default | `http://localhost:5173,http://127.0.0.1:5173` only; credentials disabled | PASS |
| Admin disabled | `POST /api/admin/reindex` | HTTP 404 (`ENABLE_ADMIN=false`) | PASS |
| Admin local-only | enabled + non-local TestClient | HTTP 403; local TestClient gets 202 | PASS |
| Error envelope | `test_api.py` | 422/500/503 contain generic messages + request id; no submitted text or stack trace | PASS |
| Timeouts | pipeline `request_timeout_s=20`, Groq `llm_timeout_s=12` | slow/failed generation degrades to extractive/template; no hang | PASS |

## 4. Frontend rendering

The markdown renderer uses `react-markdown` with `skipHtml`, an explicit element allowlist,
`unwrapDisallowed`, and a per-link exact-URL check against the five Groww pages.

| Check | How | Observed | Result |
|---|---|---|---|
| Raw HTML / XSS | mocked SSE answer containing `<img src=x onerror="window.__xss=1">` | element not rendered, `window.__xss` stayed `undefined`, no `[onerror]` node | PASS |
| Off-allowlist link | mocked `[bad link](https://evil.example)` | rendered as inert text/`span`; zero anchors to `evil.example` | PASS |
| Allowed link | same answer with the Flexi Cap URL | real anchor with `target="_blank"` + `rel="noopener noreferrer"` | PASS |
| Source card | real SSE answer | href equals the server citation; client allowlist accepts it | PASS |
| MIME sniffing | Vite/React defaults | no user HTML is injected; React escapes text nodes | PASS |

## 5. Dependency audit

| Tool | Command | Observed | Result |
|---|---|---|---|
| npm audit | `npm audit --omit=dev` | 0 vulnerabilities across 264 dependencies (91 prod) | PASS |
| pip-audit | `python -m pip_audit` | not installed in the project venv; dependency scan not run | N/A |
| pip check | `python -m pip check` | `No broken requirements found.` | PASS |

## 6. Residual notes

- There is no Content-Security-Policy header; the app relies on React escaping,
  `skipHtml`, and the link allowlist. A reverse proxy could add CSP for a public deploy.
- The `output/` folder and browser screenshots are local artifacts, not part of the API.
- `pip-audit` can be added to CI later; it is intentionally not added to runtime requirements.
