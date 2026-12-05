"""P3 embedder tests: shape, normalization, determinism, and fallbacks."""

from __future__ import annotations

import numpy as np
import pytest

from app.errors import EmbeddingError
from app.rag import embedder


class _FakeModel:
    def __init__(self, dim: int = embedder.EMBED_DIM) -> None:
        self.dim = dim
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def encode(self, texts, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append((list(texts), kwargs))
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for index in range(len(texts)):
            vectors[index, index % self.dim] = 1.0
        return vectors


def test_embed_texts_shape_dtype_and_norms(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModel()
    monkeypatch.setattr(embedder, "get_model", lambda: fake)

    vectors = embedder.embed_texts(["alpha", "beta", "gamma"])

    assert vectors.shape == (3, embedder.EMBED_DIM)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    _, kwargs = fake.calls[0]
    assert kwargs["batch_size"] == 32
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True
    assert kwargs["show_progress_bar"] is False


def test_embed_query_returns_one_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embedder, "get_model", lambda: _FakeModel())
    vector = embedder.embed_query("exit load")
    assert vector.shape == (embedder.EMBED_DIM,)
    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_embed_texts_is_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embedder, "get_model", lambda: _FakeModel())
    first = embedder.embed_texts(["same input", "another input"])
    second = embedder.embed_texts(["same input", "another input"])
    assert np.array_equal(first, second)


def test_embed_texts_rejects_empty_batch() -> None:
    with pytest.raises(EmbeddingError, match="empty batch"):
        embedder.embed_texts([])


def test_embed_texts_rejects_blank_text() -> None:
    with pytest.raises(EmbeddingError, match="non-empty"):
        embedder.embed_texts(["valid", "   "])


def test_embed_texts_rejects_wrong_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embedder, "get_model", lambda: _FakeModel(dim=10))
    with pytest.raises(EmbeddingError, match="shape"):
        embedder.embed_texts(["alpha"])


def test_real_model_if_cached() -> None:
    if not embedder.model_cached():
        pytest.skip("MiniLM weights are not cached")
    vectors = embedder.embed_texts(["hello world", "exit load of HDFC ELSS"])
    assert vectors.shape == (2, embedder.EMBED_DIM)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
