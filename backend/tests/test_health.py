"""P0 smoke tests for the FastAPI surface."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.rag import embedder


def test_health_returns_200_and_empty_rag_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
    monkeypatch.setattr(embedder, "is_loaded", lambda: False)
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["corpus_docs"] == 5
    assert data["collection_count"] == 0
    assert data["model_loaded"] is False
    assert data["llm_reachable"] is False
    assert data["version"] == "0.1.0"


def test_corpus_lists_five_documents() -> None:
    with TestClient(app) as client:
        response = client.get("/api/corpus")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 5
    assert {item["doc_id"] for item in data} == {
        "hdfc_amc",
        "hdfc_large_cap",
        "hdfc_flexi_cap",
        "hdfc_elss",
        "hdfc_mid_cap",
    }
    assert sum(item["chunk_count"] for item in data) == 43
    assert all(item["chunk_count"] > 0 for item in data)
    assert all(item["fetched_at"] for item in data)
    assert all(item["url"].startswith("https://groww.in/") for item in data)


def test_admin_reindex_is_hidden_by_default() -> None:
    with TestClient(app) as client:
        response = client.post("/api/admin/reindex")
    assert response.status_code == 404


def test_root_metadata() -> None:
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert response.json()["health"] == "/api/health"
