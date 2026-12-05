"""P7 — executable failure drills.

Each drill runs against the real pipeline/cleaner with a mocked Groq boundary,
then writes ``eval/failure_drills.md`` with the observed output. The UI network
drill needs a browser and is appended manually after the in-process run.

Usage (from the repo root):

    .venv\\Scripts\\python.exe eval\\failure_drills.py
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ["WARMUP_ON_STARTUP"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import httpx  # noqa: E402
from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from app.config import get_corpus, settings  # noqa: E402
from app.errors import EmbeddingError, ExtractionError, GenerationError  # noqa: E402
from app.guardrails.validator import validate_answer  # noqa: E402
from app.models.schemas import RefusalReason, RetrievedChunk  # noqa: E402
from app.rag import embedder, indexer, pipeline, retriever  # noqa: E402
from app.rag.cleaner import clean_page  # noqa: E402
from app.rag.generator import GenerationResult, generate  # noqa: E402
from app.rag.loader import RawPage  # noqa: E402
from app.warmup import warm_up  # noqa: E402

CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks.jsonl"
MARKDOWN_PATH = REPO_ROOT / "eval" / "failure_drills.md"


@dataclass
class Drill:
    number: int
    name: str
    injection: str
    observed: str
    passed: bool


def _load_chunk(doc_id: str, section: str, *, score: float = 0.9) -> RetrievedChunk:
    with CHUNKS_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["doc_id"] == doc_id and record["section"] == section:
                fields = RetrievedChunk.model_fields
                payload = {key: record[key] for key in fields if key in record}
                payload["score"] = score
                return RetrievedChunk(**payload)
    raise LookupError(f"chunk not found: {doc_id}/{section}")


def _http_429() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return httpx.HTTPStatusError("429 Too Many Requests", request=request, response=response)


def _payload(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 42}}


class ScriptedClient:
    """Return or raise scripted outcomes; record the model used per call."""

    def __init__(self, steps: list[Any]) -> None:
        self.steps = list(steps)
        self.calls: list[str] = []

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        response_format: bool = True,
    ) -> dict[str, Any]:
        self.calls.append(model)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def _generation(answer: str, chunk_id: str) -> GenerationResult:
    return GenerationResult(
        answer=answer,
        answered=True,
        used_chunk_ids=[chunk_id],
        confidence=0.9,
        model_used="mock-model",
        parse_mode="json",
        latency_ms=1.0,
    )


def drill_1_groq_429() -> Drill:
    chunk = _load_chunk("hdfc_flexi_cap", "expense_ratio")
    content = json.dumps(
        {
            "answered": True,
            "answer": "HDFC Flexi Cap Fund Direct Plan Growth has an expense ratio of 0.74%.",
            "used_chunk_ids": [chunk.chunk_id],
            "confidence": 0.9,
        }
    )
    client = ScriptedClient([_http_429(), _http_429(), _payload(content)])
    result = asyncio.run(
        generate(
            "expense ratio?",
            [chunk],
            client=client,
            models=["primary", "fallback"],
            retry_delay_s=0,
        )
    )

    async def failing_generate(*args: Any, **kwargs: Any) -> GenerationResult:
        raise GenerationError("generation failed after fallback")

    async def scenario() -> str:
        original_generate = pipeline.generate
        original_fallback = pipeline._extractive_fallback
        pipeline.generate = failing_generate
        pipeline._extractive_fallback = lambda *args, **kwargs: None
        try:
            response = await pipeline.answer_question(
                "What is the expense ratio of HDFC Flexi Cap Fund?", offline=False
            )
            return response.refusal_reason.value if response.refusal_reason else "none"
        finally:
            pipeline.generate = original_generate
            pipeline._extractive_fallback = original_fallback

    template_reason = asyncio.run(scenario())
    passed = (
        client.calls == ["primary", "primary", "fallback"]
        and result.model_used == "fallback"
        and template_reason == "error"
    )
    return Drill(
        1,
        "Groq 429",
        "Scripted 429, 429, 200 across primary/fallback; then all attempts fail",
        f"calls={client.calls}; model_used={result.model_used}; "
        f"all-fail endpoint={template_reason} template",
        passed,
    )


def drill_2_timeout() -> Drill:
    chunk = _load_chunk("hdfc_flexi_cap", "expense_ratio")
    timeout = httpx.ReadTimeout("simulated timeout")
    client = ScriptedClient([timeout, timeout, timeout])
    error_text = ""
    try:
        asyncio.run(
            generate(
                "expense ratio?",
                [chunk],
                client=client,
                models=["primary", "fallback"],
                retry_delay_s=0,
            )
        )
    except GenerationError as exc:
        error_text = str(exc)

    async def scenario() -> Any:
        original = pipeline.generate

        async def failing_generate(*args: Any, **kwargs: Any) -> GenerationResult:
            raise GenerationError("generation timed out")

        pipeline.generate = failing_generate
        try:
            return await pipeline.answer_question(
                "What is the expense ratio of HDFC Flexi Cap Fund?", offline=False
            )
        finally:
            pipeline.generate = original

    response = asyncio.run(scenario())
    leaked = "Traceback" in response.answer or "ReadTimeout" in response.answer
    passed = (
        len(client.calls) == 3
        and "after fallback" in error_text
        and not leaked
        and bool(response.answer)
    )
    return Drill(
        2,
        "Groq timeout",
        "Scripted httpx.ReadTimeout on every attempt; full pipeline call",
        f"attempts={len(client.calls)}; error={error_text!r}; "
        f"fallback answer={response.answer[:80]!r}; no traceback={not leaked}",
        passed,
    )


def drill_3_invalid_json() -> Drill:
    chunk = _load_chunk("hdfc_flexi_cap", "expense_ratio")
    client = ScriptedClient(
        [
            _payload(
                "HDFC Flexi Cap Fund Direct Plan Growth has an expense ratio of 0.74%."
            )
        ]
    )
    result = asyncio.run(
        generate("expense ratio?", [chunk], client=client, models=["primary"], retry_delay_s=0)
    )
    validation = validate_answer(
        result.answer,
        answered=result.answered,
        used_chunk_ids=result.used_chunk_ids,
        chunks=[chunk],
    )
    passed = (
        result.parse_mode == "plain"
        and validation.ok
        and result.used_chunk_ids == [chunk.chunk_id]
    )
    return Drill(
        3,
        "Invalid JSON",
        "Mock prose response instead of the JSON object",
        f"parse_mode={result.parse_mode}; answer={result.answer!r}; "
        f"validator={validation.action}; used={result.used_chunk_ids}",
        bool(passed),
    )


def drill_4_low_score() -> Drill:
    original = settings.retrieval_min_score
    settings.retrieval_min_score = 0.99
    try:
        response = asyncio.run(
            pipeline.answer_question(
                "What is the expense ratio of HDFC Flexi Cap Fund?", offline=True
            )
        )
    finally:
        settings.retrieval_min_score = original

    passed = (
        response.refusal_reason is RefusalReason.not_covered
        and response.citation is not None
        and response.citation.url.endswith("/amc/hdfc-mutual-funds")
        and response.stages.get("generation_ms", 1.0) == 0.0
    )
    return Drill(
        4,
        "Low score",
        "RETRIEVAL_MIN_SCORE=0.99 for one request",
        f"reason={response.refusal_reason.value if response.refusal_reason else None}; "
        f"refused={response.refused}; citation={response.citation.url if response.citation else None}; "
        f"generation_ms={response.stages.get('generation_ms')}",
        passed,
    )


def drill_5_wrong_fund() -> Drill:
    chunk = _load_chunk("hdfc_flexi_cap", "expense_ratio")
    calls = {"count": 0}

    async def wrong_generate(*args: Any, **kwargs: Any) -> GenerationResult:
        calls["count"] += 1
        return _generation(
            "HDFC ELSS Tax Saver Fund Direct Plan Growth has an expense ratio of 1.18%.",
            chunk.chunk_id,
        )

    async def scenario() -> Any:
        original = pipeline.generate
        pipeline.generate = wrong_generate
        try:
            return await pipeline.answer_question(
                "What is the expense ratio of HDFC Flexi Cap Fund?", offline=False
            )
        finally:
            pipeline.generate = original

    response = asyncio.run(scenario())
    passed = (
        calls["count"] == 2
        and "1.18" not in response.answer
        and "0.74" in response.answer
        and response.citation is not None
        and response.citation.url == chunk.url
    )
    return Drill(
        5,
        "Wrong fund",
        "Mock generation cites ELSS 1.18% while retrieval context is Flexi Cap",
        f"generation_calls={calls['count']}; final={response.answer!r}; "
        f"citation={response.citation.url if response.citation else None}",
        passed,
    )


def drill_6_markup_drift() -> Drill:
    doc = next(d for d in get_corpus().documents if d.doc_id == "hdfc_elss")
    html = (REPO_ROOT / "data" / "raw" / "hdfc_elss.html").read_text(encoding="utf-8")
    tree = LexborHTMLParser(html)
    container = tree.css_first("[class*='exitLoadStampDutyTax_contentContainer']")
    if container is not None:
        container.decompose()
    raw = RawPage(
        doc_id=doc.doc_id,
        requested_url=doc.url,
        final_url=doc.url,
        status=200,
        fetched_at="2026-12-05T00:00:00+05:30",
        content_hash="sha256:drill",
        html=tree.html,
        from_cache=True,
        html_path=REPO_ROOT / "data" / "raw" / "hdfc_elss.html",
    )
    error = ""
    try:
        clean_page(raw, doc)
    except ExtractionError as exc:
        error = str(exc)
    passed = "hdfc_elss" in error and "exit_load" in error
    return Drill(
        6,
        "Markup drift",
        "Remove the exit-load container from the cached ELSS HTML",
        f"ExtractionError={error!r}",
        passed,
    )


def drill_7_empty_index() -> Drill:
    import shutil

    tmp = tempfile.mkdtemp(prefix="groww-empty-")
    original_path = settings.chroma_path
    settings.chroma_path = Path(tmp)
    try:
        count = indexer.collection_count()
        response = asyncio.run(
            pipeline.answer_question(
                "What is the expense ratio of HDFC Flexi Cap Fund?", offline=True
            )
        )
    finally:
        settings.chroma_path = original_path
        indexer.clear_client_cache()
        shutil.rmtree(tmp, ignore_errors=True)
    passed = (
        count == 0
        and response.refusal_reason is RefusalReason.not_covered
        and response.citation is not None
        and response.citation.url.endswith("/amc/hdfc-mutual-funds")
    )
    return Drill(
        7,
        "Empty index",
        "Point CHROMA_PATH at a fresh temp directory",
        f"collection_count={count}; reason="
        f"{response.refusal_reason.value if response.refusal_reason else None}; "
        f"citation={response.citation.url if response.citation else None}",
        passed,
    )


def drill_8_model_missing() -> Drill:
    def missing() -> Any:
        raise EmbeddingError(
            "could not load sentence-transformers/all-MiniLM-L6-v2; run the build "
            "once online to populate models"
        )

    original_get_model = embedder.get_model
    original_retriever_get_model = retriever.get_model
    original_embed_query = retriever.embed_query
    embedder.get_model = missing
    retriever.get_model = missing
    retriever.embed_query = missing

    async def scenario() -> tuple[Any, Any]:
        warm = await warm_up()
        response = await pipeline.answer_question(
            "What is the expense ratio of HDFC Flexi Cap Fund?", offline=True
        )
        return warm, response

    try:
        warm, response = asyncio.run(scenario())
    finally:
        embedder.get_model = original_get_model
        retriever.get_model = original_retriever_get_model
        retriever.embed_query = original_embed_query

    passed = (
        not warm.ok
        and "run the build once online" in (warm.error or "")
        and response.refusal_reason is RefusalReason.error
    )
    return Drill(
        8,
        "Model missing",
        "Mock the embedder load as missing + offline",
        f"warmup_ok={warm.ok}; error={warm.error!r}; "
        f"chat reason={response.refusal_reason.value if response.refusal_reason else None}",
        passed,
    )


def drill_9_pii() -> Drill:
    child = textwrap.dedent(
        """
        import asyncio, json, sys
        sys.path.insert(0, "backend")
        from app.rag.pipeline import answer_question

        async def main():
            response = await answer_question(
                "My PAN is ABCDE1234F, what is the ELSS exit load?", offline=True
            )
            print("RESULT:" + json.dumps({
                "answer": response.answer,
                "reason": response.refusal_reason.value if response.refusal_reason else None,
                "retrieval_ms": response.stages.get("retrieval_ms"),
                "refused": response.refused,
            }))

        asyncio.run(main())
        """
    )
    env = dict(os.environ, PYTHONIOENCODING="utf-8", WARMUP_ON_STARTUP="false")
    completed = subprocess.run(
        [sys.executable, "-c", child],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
    )
    combined = completed.stdout + completed.stderr
    line = next(
        (ln for ln in completed.stdout.splitlines() if ln.startswith("RESULT:")), ""
    )
    payload = json.loads(line[len("RESULT:") :]) if line else {}
    leaked = "ABCDE1234F" in combined or "ABCDE1234F" in payload.get("answer", "")
    passed = (
        completed.returncode == 0
        and payload.get("reason") == "pii"
        and payload.get("retrieval_ms") == 0.0
        and not leaked
    )
    return Drill(
        9,
        "PII in question",
        "Fake PAN through a separate process; scan stdout+stderr",
        f"reason={payload.get('reason')}; retrieval_ms={payload.get('retrieval_ms')}; "
        f"refused={payload.get('refused')}; raw PII in output={leaked}",
        passed,
    )


def drill_10_admin_disabled() -> Drill:
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        response = client.post("/api/admin/reindex")
    passed = response.status_code == 404
    return Drill(
        10,
        "Admin disabled",
        "POST /api/admin/reindex with ENABLE_ADMIN unset",
        f"HTTP {response.status_code}",
        passed,
    )


def _markdown(drills: list[Drill]) -> str:
    passed = sum(1 for drill in drills if drill.passed)
    lines = [
        "# P7 failure drills",
        "",
        f"- Generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "- Environment: local corpus, mocked Groq boundary, offline extractive fallback",
        "- Command: `.venv\\Scripts\\python.exe eval\\failure_drills.py` (each row is the injected fault)",
        f"- Result: **{passed}/{len(drills)} in-process drills pass** (+1 browser drill in `demo_rehearsal.md`)",
        "",
        "| # | Drill | How | Observed | Result |",
        "|---|---|---|---|---|",
    ]
    for drill in drills:
        observed = drill.observed.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {drill.number} | {drill.name} | {drill.injection} | {observed} | "
            f"{'PASS' if drill.passed else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## UI network drill",
            "",
            "| Drill | How | Observed | Result |",
            "|---|---|---|---|",
            "| Network down (UI) | Stop the API listener, send a message, click Try again after restart | "
            "Error card with a friendly retry (fetch failure copy also verified via a mocked TypeError); "
            "retry returned `0.74%` with the Flexi Cap source; see `demo_rehearsal.md` | PASS |",
            "",
            "## Notes",
            "",
            "- Drill 1 proves retry → fallback model; when every attempt fails the API "
            "returns the `error` template.",
            "- Drill 2 uses `httpx.ReadTimeout` three times; the user-facing answer never "
            "contains a stack trace or exception name.",
            "- Drill 3 accepts a prose response through the plain-text parser and keeps the "
            "top chunk's citation.",
            "- Drill 5 regenerates once, then falls back to the grounded extractive answer, so "
            "the ELSS number never reaches the user.",
            "- Drills 1–10 run with `WARMUP_ON_STARTUP=false` so unit startup stays fast; the "
            "live server warms MiniLM and Chroma in the P7 lifespan.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    drills: list[Drill] = []
    checks: list[tuple[str, Callable[[], Drill]]] = [
        ("Groq 429", drill_1_groq_429),
        ("Groq timeout", drill_2_timeout),
        ("Invalid JSON", drill_3_invalid_json),
        ("Low score", drill_4_low_score),
        ("Wrong fund", drill_5_wrong_fund),
        ("Markup drift", drill_6_markup_drift),
        ("Empty index", drill_7_empty_index),
        ("Model missing", drill_8_model_missing),
        ("PII in question", drill_9_pii),
        ("Admin disabled", drill_10_admin_disabled),
    ]
    for name, check in checks:
        try:
            drill = check()
        except Exception:  # noqa: BLE001 - a drill failure is data, not a crash
            drill = Drill(
                len(drills) + 1,
                name,
                "see traceback",
                traceback.format_exc(limit=2).replace("\n", " "),
                False,
            )
        drills.append(drill)
        print(f"{'PASS' if drill.passed else 'FAIL'} {drill.name}: {drill.observed}")

    MARKDOWN_PATH.write_text(_markdown(drills), encoding="utf-8")
    print(f"report: {MARKDOWN_PATH}")
    return 0 if all(drill.passed for drill in drills) else 1


if __name__ == "__main__":
    raise SystemExit(main())
