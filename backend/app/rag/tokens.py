"""MiniLM token counting for the hard chunk-size ceiling.

The tokenizer is read from the local cache only. If it is not cached yet (fresh
machine, offline demo), chunking falls back to a 4-chars-per-token estimate and
records a warning; it never blocks a build on a network call.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from app.config import settings
from app.logging import get_logger

log = get_logger(__name__)

MAX_EMBED_TOKENS = 220
MINILM_TRUNCATION = 256
CHARS_PER_TOKEN = 4


@lru_cache(maxsize=1)
def load_tokenizer() -> Any | None:
    """Load the MiniLM tokenizer from ``models/``; return None if unavailable."""
    try:
        from transformers import AutoTokenizer
    except Exception as exc:  # pragma: no cover - import failure is environmental
        log.warning("tokenizer_import_failed", error=type(exc).__name__)
        return None

    try:
        return AutoTokenizer.from_pretrained(
            settings.embed_model,
            cache_dir=str(settings.model_cache_dir),
            local_files_only=True,
        )
    except Exception as exc:
        log.warning(
            "tokenizer_not_cached",
            model=settings.embed_model,
            error=type(exc).__name__,
        )
        return None


def tokenizer_available() -> bool:
    return load_tokenizer() is not None


def count_tokens(text: str) -> int:
    """Count word pieces including special tokens; heuristic when uncached."""
    tokenizer = load_tokenizer()
    if tokenizer is None:
        return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))
    # verbose=False suppresses the >512-token advisory; the ceiling is 220.
    return len(tokenizer.encode(text, add_special_tokens=True, verbose=False))


__all__ = [
    "CHARS_PER_TOKEN",
    "MAX_EMBED_TOKENS",
    "MINILM_TRUNCATION",
    "count_tokens",
    "load_tokenizer",
    "tokenizer_available",
]
