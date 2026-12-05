"""P7 — startup warm-up and keep-alive client tests."""

from __future__ import annotations

import asyncio

import pytest

from app.rag import embedder, generator, indexer
from app.warmup import warm_up


def test_warm_up_loads_model_query_and_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_get_model() -> object:
        calls.append("model")
        return object()

    def fake_embed_query(text: str) -> list[float]:
        calls.append(f"query:{text}")
        return [0.0]

    def fake_count(**_: object) -> int:
        calls.append("collection")
        return 43

    monkeypatch.setattr(embedder, "get_model", fake_get_model)
    monkeypatch.setattr(embedder, "embed_query", fake_embed_query)
    monkeypatch.setattr(indexer, "collection_count", fake_count)

    result = asyncio.run(warm_up())

    assert result.ok is True
    assert result.collection_count == 43
    assert result.error is None
    assert result.total_ms >= 0.0
    assert calls[0] == "model"
    assert calls[-1] == "collection"


def test_warm_up_reports_missing_model_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing() -> object:
        raise RuntimeError("could not load model")

    monkeypatch.setattr(embedder, "get_model", missing)
    monkeypatch.setattr(embedder, "model_cached", lambda: False)

    result = asyncio.run(warm_up())

    assert result.ok is False
    assert "could not load model" in (result.error or "")


def test_shared_groq_client_is_reused_and_closed() -> None:
    async def scenario() -> None:
        first = generator._shared_client(
            base_url="https://api.groq.com/openai/v1",
            timeout_s=12.0,
            api_key="test-key",
        )
        second = generator._shared_client(
            base_url="https://api.groq.com/openai/v1",
            timeout_s=12.0,
            api_key="test-key",
        )
        assert first is second
        await generator.aclose_shared_client()
        assert first.is_closed

    asyncio.run(scenario())
