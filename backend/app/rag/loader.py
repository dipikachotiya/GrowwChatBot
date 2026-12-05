"""RAG stage 1a â€” fetch the five allowlisted pages once and cache them.

Rules enforced here, not in a prompt:
- host must be ``groww.in`` and the path must be one of the five configured paths;
- redirects are followed manually, at most two hops, and every hop is re-checked;
- links found inside a page are never followed;
- a cached copy is reused unless ``refresh=True``;
- ``robots.txt`` is consulted once per process before the first network fetch.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
from zoneinfo import ZoneInfo

import httpx

from app.config import CorpusDocument, is_allowed_url, normalize_path, settings
from app.errors import AllowlistError, FetchError
from app.logging import get_logger

log = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 GrowwChatbot/0.1 (+demo)"
)
REQUEST_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-IN,en;q=0.9",
}
RETRY_STATUS = {429, 500, 502, 503, 504}
REDIRECT_STATUS = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 2
MIN_BODY_CHARS = 5_000
ROBOTS_URL = "https://groww.in/robots.txt"


@dataclass(frozen=True)
class RawPage:
    """A cached HTML page plus the provenance needed for citations."""

    doc_id: str
    requested_url: str
    final_url: str
    status: int
    fetched_at: str
    content_hash: str
    html: str
    from_cache: bool
    html_path: Path


def ist_now() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _ist_mtime(path: Path) -> str:
    """Best-effort fetch date when a meta sidecar is missing or corrupt."""
    return datetime.fromtimestamp(path.stat().st_mtime, IST).isoformat(timespec="seconds")


def sha256_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def html_path_for(doc: CorpusDocument) -> Path:
    return settings.raw_dir / f"{doc.doc_id}.html"


def meta_path_for(doc: CorpusDocument) -> Path:
    return settings.raw_dir / f"{doc.doc_id}.meta.json"


def ensure_allowlisted(url: str) -> str:
    """Raise ``AllowlistError`` unless ``url`` is one of the five corpus URLs."""
    if not is_allowed_url(url):
        raise AllowlistError(f"URL is not on the five-page allowlist: {url}")
    return url


class RobotsGate:
    """Tiny robots.txt wrapper. A fetch failure is logged, not fatal."""

    def __init__(self, client: httpx.Client) -> None:
        self._parser: RobotFileParser | None = None
        self._loaded = False
        self._client = client

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            response = self._client.get(ROBOTS_URL, timeout=10.0)
            if response.status_code == 200:
                parser = RobotFileParser()
                parser.parse(response.text.splitlines())
                self._parser = parser
            else:
                log.warning("robots_unavailable", status=response.status_code)
        except httpx.HTTPError as exc:
            log.warning("robots_unavailable", error=type(exc).__name__)

    def allowed(self, url: str) -> bool:
        self._load()
        if self._parser is None:
            return True
        return self._parser.can_fetch(USER_AGENT, url)


def _meta_payload(page: RawPage) -> dict[str, object]:
    return {
        "doc_id": page.doc_id,
        "requested_url": page.requested_url,
        "final_url": page.final_url,
        "status": page.status,
        "fetched_at": page.fetched_at,
        "content_hash": page.content_hash,
        "bytes": len(page.html.encode("utf-8")),
    }


def _write_cache(page: RawPage, html_file: Path, meta_file: Path) -> None:
    _atomic_write(html_file, page.html)
    _atomic_write(meta_file, json.dumps(_meta_payload(page), indent=2, sort_keys=True) + "\n")


def _read_cache(doc: CorpusDocument, html_file: Path, meta_file: Path) -> RawPage | None:
    if not html_file.exists():
        return None
    html = html_file.read_text(encoding="utf-8")
    meta: dict[str, object] = {}
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log.warning("meta_corrupt", doc_id=doc.doc_id, path=str(meta_file))
    fetched_at = str(meta.get("fetched_at") or _ist_mtime(html_file))
    content_hash = str(meta.get("content_hash") or sha256_text(html))
    final_url = str(meta.get("final_url") or doc.url)
    ensure_allowlisted(final_url)
    return RawPage(
        doc_id=doc.doc_id,
        requested_url=str(meta.get("requested_url") or doc.url),
        final_url=final_url,
        status=int(meta.get("status") or 200),
        fetched_at=fetched_at,
        content_hash=content_hash,
        html=html,
        from_cache=True,
        html_path=html_file,
    )


def _request_with_redirects(client: httpx.Client, doc: CorpusDocument) -> httpx.Response:
    url = doc.url
    for hop in range(MAX_REDIRECTS + 1):
        response = client.get(url, follow_redirects=False, timeout=20.0)
        if response.status_code not in REDIRECT_STATUS:
            return response
        location = response.headers.get("location")
        if not location:
            raise FetchError(f"{doc.doc_id}: redirect without a Location header")
        target = urljoin(url, location)
        ensure_allowlisted(target)
        log.info("redirect_followed", doc_id=doc.doc_id, hop=hop + 1, target=target)
        url = target
    raise FetchError(f"{doc.doc_id}: more than {MAX_REDIRECTS} redirects")


def _fetch_network(
    doc: CorpusDocument,
    client: httpx.Client,
    robots: RobotsGate | None,
) -> RawPage:
    ensure_allowlisted(doc.url)
    if robots is not None and not robots.allowed(doc.url):
        raise AllowlistError(f"{doc.doc_id}: disallowed by robots.txt")

    last_error: str | None = None
    for attempt in range(3):
        try:
            response = _request_with_redirects(client, doc)
        except httpx.HTTPError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                html = response.text
                if len(html) < MIN_BODY_CHARS:
                    raise FetchError(
                        f"{doc.doc_id}: body too short ({len(html)} chars); page may need JS"
                    )
                return RawPage(
                    doc_id=doc.doc_id,
                    requested_url=doc.url,
                    final_url=str(response.url),
                    status=response.status_code,
                    fetched_at=ist_now(),
                    content_hash=sha256_text(html),
                    html=html,
                    from_cache=False,
                    html_path=html_path_for(doc),
                )
            if response.status_code not in RETRY_STATUS:
                raise FetchError(
                    f"{doc.doc_id}: HTTP {response.status_code} for {response.url}"
                )
            last_error = f"HTTP {response.status_code}"
        if attempt < 2:
            delay = 2**attempt  # 1 s, then 2 s
            log.warning(
                "fetch_retry",
                doc_id=doc.doc_id,
                attempt=attempt + 1,
                delay_s=delay,
                error=last_error,
            )
            time.sleep(delay)
    raise FetchError(f"{doc.doc_id}: fetch failed after 3 attempts ({last_error})")


def fetch_document(
    doc: CorpusDocument,
    *,
    refresh: bool = False,
    client: httpx.Client | None = None,
    robots: RobotsGate | None = None,
) -> RawPage:
    """Return a cached page, or fetch and cache it when ``refresh`` is set."""
    html_file = html_path_for(doc)
    meta_file = meta_path_for(doc)

    if not refresh:
        cached = _read_cache(doc, html_file, meta_file)
        if cached is not None:
            log.info("cache_hit", doc_id=doc.doc_id, path=str(html_file))
            return cached

    owns_client = client is None
    client = client or httpx.Client(headers=REQUEST_HEADERS, follow_redirects=False)
    try:
        page = _fetch_network(doc, client, robots)
    finally:
        if owns_client:
            client.close()

    _write_cache(page, html_file, meta_file)
    log.info(
        "page_fetched",
        doc_id=doc.doc_id,
        status=page.status,
        bytes=len(page.html.encode("utf-8")),
        hash=page.content_hash[:20],
    )
    return page


def load_all(
    documents: Iterable[CorpusDocument],
    *,
    refresh: bool = False,
) -> list[RawPage]:
    """Fetch/cache every corpus document, in config order."""
    docs = list(documents)
    settings.ensure_dirs()
    pages: list[RawPage] = []
    with httpx.Client(headers=REQUEST_HEADERS, follow_redirects=False) as client:
        robots = RobotsGate(client)
        for doc in docs:
            pages.append(fetch_document(doc, refresh=refresh, client=client, robots=robots))
    return pages


def validate_final_url(url: str) -> str:
    """Public helper used by tests: allowlist check + path normalization."""
    ensure_allowlisted(url)
    return normalize_path(urlparse(url).path)


__all__ = [
    "RawPage",
    "RobotsGate",
    "ensure_allowlisted",
    "fetch_document",
    "html_path_for",
    "ist_now",
    "load_all",
    "meta_path_for",
    "sha256_text",
    "validate_final_url",
]
