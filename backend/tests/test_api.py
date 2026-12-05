"""P5d — API contract, SSE order, meta routes, and error-handler tests."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api import routes_chat, routes_meta
from app.config import settings
from app.errors import RetrievalError
from app.main import app
from app.models.schemas import ChatResponse, Citation
from app.rag import llm_health


def _citation() -> Citation:
    return Citation(
        url="https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        title="HDFC ELSS Tax Saver Fund Direct Plan Growth",
        section="lock_in",
        last_updated="2026-12-03",
    )


def _response(answer: str = "HDFC ELSS has a lock-in of 3 years.") -> ChatResponse:
    return ChatResponse(
        request_id="req_test123",
        answer=answer,
        refused=False,
        refusal_reason=None,
        citation=_citation(),
        retrieval=[],
        stages={
            "pii_ms": 0.1,
            "intent_ms": 0.2,
            "fund_ms": 0.1,
            "retrieval_ms": 12.0,
            "generation_ms": 800.0,
            "validation_ms": 1.0,
            "total_ms": 813.4,
        },
        model="qwen/qwen3.8-27b",
    )


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        assert event_name
        events.append((event_name, data))
    return events


def test_chat_json_contract(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    async def fake_process(payload: Any) -> ChatResponse:
        seen.append(payload)
        return _response()

    monkeypatch.setattr(routes_chat.pipeline, "process", fake_process)
    response = client.post(
        "/api/chat",
        json={
            "message": "What is the lock-in of HDFC ELSS?",
            "session_id": "s_test",
            "fund_hint": None,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "req_test123"
    assert body["answer"] == "HDFC ELSS has a lock-in of 3 years."
    assert body["refused"] is False
    assert body["refusal_reason"] is None
    assert body["citation"]["url"].startswith("https://groww.in/")
    assert body["stages"]["retrieval_ms"] == 12.0
    assert body["model"] == "qwen/qwen3.8-27b"
    assert seen[0].session_id == "s_test"


def test_chat_empty_message_is_clean_422(client: TestClient) -> None:
    response = client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["retryable"] is False
    assert body["error"]["fields"][0]["path"] == "message"
    assert "input" not in body["error"]
    assert "request_id" in body


def test_invalid_json_is_clean_422(client: TestClient) -> None:
    response = client.post(
        "/api/chat",
        content="{not-json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert "not-json" not in response.text


def test_sse_event_order_and_token_reassembly(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = "HDFC ELSS Tax Saver Fund Direct Plan Growth has a lock-in of 3 years."

    async def fake_process(payload: Any) -> ChatResponse:
        return _response(answer)

    monkeypatch.setattr(routes_chat.pipeline, "process", fake_process)
    monkeypatch.setattr(routes_chat.settings, "stream_delay_s", 0.0)

    response = client.post(
        "/api/chat/stream", json={"message": "ELSS lock-in?"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"

    events = _parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[:5] == ["stage"] * 5
    assert [data["stage"] for _, data in events[:5]] == list(routes_chat.SSE_STAGES)
    assert "token" in names
    assert names.index("citation") > max(
        index for index, name in enumerate(names) if name == "token"
    )
    assert names[-2:] == ["citation", "done"]
    assert names.index("token") > max(
        index for index, name in enumerate(names) if name == "stage"
    )

    tokens = "".join(data["text"] for name, data in events if name == "token")
    done = events[-1][1]
    assert tokens == answer
    assert done["answer"] == tokens
    assert done["citation"] == _citation().model_dump(mode="json")
    assert done["request_id"] == "req_test123"


def test_sse_error_event_is_safe(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail_process(payload: Any) -> ChatResponse:
        raise RuntimeError("secret-internal-detail")

    monkeypatch.setattr(routes_chat.pipeline, "process", fail_process)
    response = client.post("/api/chat/stream", json={"message": "hello"})
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert len(events) == 1
    name, data = events[0]
    assert name == "error"
    assert data["retryable"] is True
    assert "secret-internal-detail" not in response.text
    assert "Traceback" not in response.text


def test_json_retrieval_failure_is_503_without_internals(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail_process(payload: Any) -> ChatResponse:
        raise RetrievalError("sqlite password=secret")

    monkeypatch.setattr(routes_chat.pipeline, "process", fail_process)
    response = client.post("/api/chat", json={"message": "hello"})
    assert response.status_code == 503
    assert response.json()["error"]["retryable"] is True
    assert "password" not in response.text


def test_unhandled_error_is_generic_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_process(payload: Any) -> ChatResponse:
        raise RuntimeError("secret-internal-detail")

    monkeypatch.setattr(routes_chat.pipeline, "process", fail_process)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.post("/api/chat", json={"message": "hello"})
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["retryable"] is True
    assert "secret-internal-detail" not in response.text
    assert "Traceback" not in response.text
    assert body["request_id"].startswith("req_")


def test_corpus_lists_five_docs_with_counts(client: TestClient) -> None:
    response = client.get("/api/corpus")
    assert response.status_code == 200
    docs = response.json()
    assert len(docs) == 5
    assert {doc["doc_id"] for doc in docs} == {
        "hdfc_amc",
        "hdfc_large_cap",
        "hdfc_flexi_cap",
        "hdfc_elss",
        "hdfc_mid_cap",
    }
    assert sum(doc["chunk_count"] for doc in docs) == 43
    assert all(doc["chunk_count"] > 0 for doc in docs)
    assert all(doc["fetched_at"] for doc in docs)


def test_corpus_missing_artifacts_is_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes_meta.answer_module, "pages_index", lambda: {})
    response = client.get("/api/corpus")
    assert response.status_code == 503
    detail = response.json()["error"]["message"]
    assert "build_index" in detail
    assert response.json()["error"]["retryable"] is True


def test_health_reports_components(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes_meta.embedder, "is_loaded", lambda: True)
    monkeypatch.setattr(routes_meta.indexer, "collection_count", lambda **_: 43)

    async def fake_probe(*, transport: Any = None) -> bool:
        return True

    monkeypatch.setattr(routes_meta.llm_health, "is_reachable", fake_probe)
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "ok",
        "model_loaded": True,
        "collection_count": 43,
        "llm_reachable": True,
        "corpus_docs": 5,
        "version": settings.app_version,
    }


def test_admin_reindex_is_404_when_disabled(client: TestClient) -> None:
    assert settings.enable_admin is False
    response = client.post("/api/admin/reindex")
    assert response.status_code == 404


def test_admin_reindex_runs_locally_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "enable_admin", True)

    def fake_reindex() -> dict[str, Any]:
        return {"status": "ok", "chunks": 43, "collection_count": 43}

    monkeypatch.setattr(routes_meta, "_reindex_sync", fake_reindex)
    with TestClient(app, client=("127.0.0.1", 12345)) as local_client:
        response = local_client.post("/api/admin/reindex")
    assert response.status_code == 202
    assert response.json()["chunks"] == 43


def test_admin_reindex_rejects_non_local_when_enabled(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    monkeypatch.setattr(settings, "enable_admin", True)
    response = client.post("/api/admin/reindex")
    assert response.status_code == 404


def test_llm_health_probe_uses_models_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("test-key"))
    llm_health.reset_health_cache()
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["auth"] = request.headers.get("authorization", "")
        return httpx.Response(200, json={"data": []})

    result = asyncio.run(
        llm_health.is_reachable(transport=httpx.MockTransport(handler))
    )
    assert result is True
    assert captured["path"].endswith("/models")
    assert captured["auth"] == "Bearer test-key"


def test_llm_health_probe_failure_is_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("test-key"))
    llm_health.reset_health_cache()

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    result = asyncio.run(
        llm_health.is_reachable(transport=httpx.MockTransport(handler))
    )
    assert result is False


def test_llm_health_without_key_is_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "groq_api_key", None)
    llm_health.reset_health_cache()
    assert asyncio.run(llm_health.is_reachable()) is False
