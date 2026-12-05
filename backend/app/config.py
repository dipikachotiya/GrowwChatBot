"""Application settings and the five-page corpus allowlist.

`config/corpus.yaml` is the single source of truth for the allowlist. Relative
paths are resolved against the repository root so commands work from any
working directory.
"""

from __future__ import annotations

import posixpath
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.errors import AllowlistError, ConfigurationError

REPO_ROOT = Path(__file__).resolve().parents[2]

ALLOWED_HOST = "groww.in"
EXPECTED_DOCUMENT_COUNT = 5
ALLOWED_ROLES = {"amc", "large_cap", "flexi_cap", "elss", "mid_cap"}

DISPLAY_NAMES = {
    "hdfc_amc": "HDFC Mutual Fund",
    "hdfc_large_cap": "HDFC Large Cap Fund Direct Growth",
    "hdfc_flexi_cap": "HDFC Flexi Cap Fund Direct Plan Growth",
    "hdfc_elss": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
    "hdfc_mid_cap": "HDFC Mid Cap Fund Direct Growth",
}


class Settings(BaseSettings):
    """Environment-backed settings loaded from `.env` at the repo root."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "GrowwChatbot"
    app_version: str = "0.1.0"
    environment: str = "development"

    groq_api_key: SecretStr | None = None
    groq_model: str = "qwen/qwen3.8-27b"
    groq_fallback_model: str = "openai/gpt-oss-20b"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: Path = Path("data")
    chroma_path: Path = Path("backend/chroma")
    model_cache_dir: Path = Path("models")
    collection: str = "hdfc_mf_v1"

    retrieval_top_k: int = Field(default=8, ge=1, le=50)
    retrieval_keep: int = Field(default=4, ge=1, le=20)
    retrieval_min_score: float = Field(default=0.30, ge=0.0, le=1.0)
    retrieval_unrouted_min_score: float = Field(default=0.65, ge=0.0, le=1.0)
    max_answer_sentences: int = Field(default=3, ge=1, le=10)

    request_timeout_s: int = Field(default=20, ge=1, le=120)
    llm_timeout_s: int = Field(default=12, ge=1, le=120)
    llm_health_timeout_s: float = Field(default=2.0, ge=0.1, le=10.0)
    llm_health_cache_s: int = Field(default=60, ge=1)
    stream_delay_s: float = Field(default=0.008, ge=0.0, le=1.0)
    session_ttl_s: int = Field(default=1800, ge=60)

    enable_admin: bool = False
    warmup_on_startup: bool = True
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"

    @field_validator("groq_api_key", mode="before")
    @classmethod
    def _empty_key_is_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("log_level")
    @classmethod
    def _valid_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL")
        return level

    @field_validator("data_dir", "chroma_path", "model_cache_dir", mode="after")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        return value if value.is_absolute() else (REPO_ROOT / value).resolve()

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def corpus_path(self) -> Path:
        return REPO_ROOT / "config" / "corpus.yaml"

    @property
    def aliases_path(self) -> Path:
        return REPO_ROOT / "config" / "aliases.yaml"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def groq_configured(self) -> bool:
        return self.groq_api_key is not None

    def ensure_dirs(self) -> None:
        for path in (self.raw_dir, self.processed_dir, self.chroma_path, self.model_cache_dir):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()


def normalize_path(path: str) -> str:
    """Normalize a URL path for exact allowlist comparison."""
    decoded = unquote(path or "/")
    decoded = re.sub(r"/+", "/", decoded)
    normalized = posixpath.normpath(decoded)
    if not normalized.startswith("/"):
        normalized = "/" + normalized
    return normalized.rstrip("/") or "/"


class CorpusDocument(BaseModel):
    doc_id: str = Field(pattern=r"^[a-z0-9_]+$")
    role: str
    url: str

    @property
    def fund_slug(self) -> str:
        return self.doc_id

    @property
    def display_name(self) -> str:
        return DISPLAY_NAMES.get(self.doc_id, self.doc_id.replace("_", " ").title())

    @property
    def path(self) -> str:
        return normalize_path(urlparse(self.url).path)


class Corpus(BaseModel):
    amc: str
    documents: list[CorpusDocument]

    @property
    def by_slug(self) -> dict[str, CorpusDocument]:
        return {doc.fund_slug: doc for doc in self.documents}

    @property
    def allowed_paths(self) -> set[str]:
        return {doc.path for doc in self.documents}


def _validate_document(doc: CorpusDocument) -> None:
    parsed = urlparse(doc.url)
    if parsed.scheme not in {"http", "https"}:
        raise AllowlistError(f"{doc.doc_id}: URL must use http/https")
    if parsed.netloc.lower() != ALLOWED_HOST:
        raise AllowlistError(
            f"{doc.doc_id}: host must be {ALLOWED_HOST}, got {parsed.netloc!r}"
        )
    if parsed.query or parsed.fragment:
        raise AllowlistError(f"{doc.doc_id}: query strings and fragments are not allowed")
    if not parsed.path.startswith("/mutual-funds/"):
        raise AllowlistError(f"{doc.doc_id}: path must start with /mutual-funds/")


def validate_corpus(payload: dict[str, Any]) -> Corpus:
    """Validate a corpus payload and enforce the five-page allowlist."""
    try:
        corpus = Corpus.model_validate(payload)
    except Exception as exc:
        raise ConfigurationError(f"Invalid corpus configuration: {exc}") from exc

    if len(corpus.documents) != EXPECTED_DOCUMENT_COUNT:
        raise AllowlistError(
            f"Corpus must contain exactly {EXPECTED_DOCUMENT_COUNT} documents, "
            f"found {len(corpus.documents)}"
        )
    if not corpus.amc.strip():
        raise ConfigurationError("Corpus 'amc' must not be empty")

    seen_ids: set[str] = set()
    seen_roles: set[str] = set()
    seen_paths: set[str] = set()
    for doc in corpus.documents:
        if doc.doc_id in seen_ids:
            raise ConfigurationError(f"Duplicate doc_id: {doc.doc_id}")
        if doc.role in seen_roles:
            raise ConfigurationError(f"Duplicate role: {doc.role}")
        if doc.role not in ALLOWED_ROLES:
            raise ConfigurationError(
                f"Unsupported role {doc.role!r}; allowed: {sorted(ALLOWED_ROLES)}"
            )
        _validate_document(doc)
        path = doc.path
        if path in seen_paths:
            raise ConfigurationError(f"Duplicate URL path: {path}")
        seen_ids.add(doc.doc_id)
        seen_roles.add(doc.role)
        seen_paths.add(path)

    missing_roles = ALLOWED_ROLES - seen_roles
    if missing_roles:
        raise ConfigurationError(f"Corpus is missing roles: {sorted(missing_roles)}")
    return corpus


def load_corpus(path: Path | None = None) -> Corpus:
    corpus_path = path or settings.corpus_path
    if not corpus_path.exists():
        raise ConfigurationError(f"Corpus file not found: {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ConfigurationError("Corpus file must contain a YAML mapping")
    return validate_corpus(payload)


@lru_cache(maxsize=1)
def get_corpus() -> Corpus:
    return load_corpus()


def is_allowed_url(url: str) -> bool:
    """Return True only for the five configured Groww URLs (trailing slash ok)."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.netloc.lower() != ALLOWED_HOST:
        return False
    if parsed.query or parsed.fragment:
        return False
    return normalize_path(parsed.path) in get_corpus().allowed_paths
