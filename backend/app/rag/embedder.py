"""P3 — MiniLM embeddings (384-d, L2-normalized, CPU only).

The model is loaded once per process from the repo-local cache. The first run
on a fresh machine may download it; every later run is offline-safe.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Sequence

import numpy as np

from app.config import settings
from app.errors import EmbeddingError
from app.logging import get_logger

log = get_logger(__name__)

EMBED_DIM = 384
BATCH_SIZE = 32
NORM_TOLERANCE = 1e-3
QUERY_CACHE_SIZE = 128

# Point Hugging Face / SentenceTransformers at the repo-local cache before
# importing either library. ``cache_folder`` below is the authoritative path;
# these env vars keep the tokenizer and any auxiliary files in the same place.
os.environ["HF_HOME"] = str(settings.model_cache_dir)
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(settings.model_cache_dir)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_MODEL: Any | None = None
_MODEL_LOCK = threading.Lock()
_FAST_QUERY_MODEL_ID: int | None = None
_FAST_QUERY_OK: bool | None = None
_FAST_QUERY_PROBE = "exit load of HDFC ELSS"
_QUERY_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()
_QUERY_CACHE_LOCK = threading.Lock()


def _load_model() -> Any:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover - import failure is environmental
        raise EmbeddingError(
            "sentence-transformers/torch is not installed; install requirements.txt"
        ) from exc

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    started = time.perf_counter()
    try:
        # Prefer the local cache; only fall back to a download on a fresh machine.
        try:
            model = SentenceTransformer(
                settings.embed_model,
                cache_folder=str(settings.model_cache_dir),
                device="cpu",
                local_files_only=True,
            )
        except Exception:
            log.warning("embedding_model_not_cached", model=settings.embed_model)
            model = SentenceTransformer(
                settings.embed_model,
                cache_folder=str(settings.model_cache_dir),
                device="cpu",
                local_files_only=False,
            )
    except Exception as exc:
        raise EmbeddingError(
            f"could not load {settings.embed_model}; run the build once online "
            f"to populate {settings.model_cache_dir}"
        ) from exc

    model.eval()
    log.info(
        "embedding_model_loaded",
        model=settings.embed_model,
        device="cpu",
        seconds=round(time.perf_counter() - started, 3),
    )
    return model


def get_model() -> Any:
    """Load the MiniLM model once per process."""
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL = _load_model()
    return _MODEL


def is_loaded() -> bool:
    """True once the model has been loaded into this process."""
    return _MODEL is not None


def model_cached() -> bool:
    """True when the weights already exist under the repo-local cache."""
    root = settings.model_cache_dir
    if not root.exists():
        return False
    return any(
        path
        for name in ("model.safetensors", "pytorch_model.bin")
        for path in root.rglob(name)
    )


def embed_texts(texts: Sequence[str], *, batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Embed texts in order; return a normalized float32 ``(n, 384)`` array."""
    items = list(texts)
    if not items:
        raise EmbeddingError("cannot embed an empty batch")
    if any(not isinstance(text, str) or not text.strip() for text in items):
        raise EmbeddingError("every text to embed must be a non-empty string")

    vectors = get_model().encode(
        items,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.shape != (len(items), EMBED_DIM):
        raise EmbeddingError(
            f"embedding shape {vectors.shape} != ({len(items)}, {EMBED_DIM})"
        )
    if not np.isfinite(vectors).all():
        raise EmbeddingError("embedding matrix contains non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=NORM_TOLERANCE):
        raise EmbeddingError(
            f"embedding norms are not ~1.0 (min={norms.min():.6f}, max={norms.max():.6f})"
        )
    return vectors


def _fast_encode_query(model: Any, text: str) -> np.ndarray:
    """Mean-pool + L2-normalize one text, matching SentenceTransformer.encode."""
    import torch

    tokens = model.tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=int(getattr(model, "max_seq_length", 256)),
        return_tensors="pt",
    )
    transformer = model[0].auto_model
    with torch.inference_mode():
        hidden = transformer(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        vector = torch.nn.functional.normalize(pooled, p=2, dim=1)
    return vector.cpu().numpy().astype(np.float32)[0]


def _fast_query_verified(model: Any) -> bool:
    """Verify the fast path once per model; fall back if it ever differs."""
    global _FAST_QUERY_MODEL_ID, _FAST_QUERY_OK
    if _FAST_QUERY_MODEL_ID != id(model):
        _FAST_QUERY_MODEL_ID = id(model)
        _FAST_QUERY_OK = None
    if _FAST_QUERY_OK is None:
        try:
            fast = _fast_encode_query(model, _FAST_QUERY_PROBE)
            slow = np.asarray(
                model.encode(
                    [_FAST_QUERY_PROBE],
                    batch_size=1,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )[0]
            _FAST_QUERY_OK = bool(
                fast.shape == slow.shape and np.allclose(fast, slow, atol=1e-4)
            )
        except Exception as exc:  # pragma: no cover - model-specific fallback
            _FAST_QUERY_OK = False
            log.warning("fast_query_path_failed", error=type(exc).__name__)
        if not _FAST_QUERY_OK:
            log.warning("fast_query_path_disabled", model=settings.embed_model)
    return bool(_FAST_QUERY_OK)


def _query_cache_key(text: str) -> str:
    payload = f"{settings.embed_model}\x00{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def clear_query_cache() -> None:
    """Drop cached query vectors; used by tests and model swaps."""
    with _QUERY_CACHE_LOCK:
        _QUERY_CACHE.clear()


def _cached_query(key: str) -> np.ndarray | None:
    with _QUERY_CACHE_LOCK:
        vector = _QUERY_CACHE.get(key)
        if vector is None:
            return None
        _QUERY_CACHE.move_to_end(key)
        return vector.copy()


def _cache_query(key: str, vector: np.ndarray) -> None:
    with _QUERY_CACHE_LOCK:
        _QUERY_CACHE[key] = vector.copy()
        _QUERY_CACHE.move_to_end(key)
        while len(_QUERY_CACHE) > QUERY_CACHE_SIZE:
            _QUERY_CACHE.popitem(last=False)


def embed_query(text: str) -> np.ndarray:
    """Embed one query with the same normalization path as documents.

    Vectors are cached by a one-way hash of the expanded query, never by raw
    text. Warm repeated questions skip the encoder and meet the P4 latency gate.
    """
    if not isinstance(text, str) or not text.strip():
        raise EmbeddingError("query must be a non-empty string")
    key = _query_cache_key(text)
    cached = _cached_query(key)
    if cached is not None:
        return cached

    model = get_model()
    vector: np.ndarray | None = None
    if _fast_query_verified(model):
        candidate = _fast_encode_query(model, text)
        norm = float(np.linalg.norm(candidate))
        if (
            candidate.shape == (EMBED_DIM,)
            and np.isfinite(candidate).all()
            and abs(norm - 1.0) <= NORM_TOLERANCE
        ):
            vector = candidate
        else:
            log.warning("fast_query_vector_invalid", norm=norm)
    if vector is None:
        vector = embed_texts([text])[0]

    _cache_query(key, vector)
    return vector


__all__ = [
    "BATCH_SIZE",
    "EMBED_DIM",
    "NORM_TOLERANCE",
    "QUERY_CACHE_SIZE",
    "clear_query_cache",
    "embed_query",
    "embed_texts",
    "get_model",
    "is_loaded",
    "model_cached",
]
