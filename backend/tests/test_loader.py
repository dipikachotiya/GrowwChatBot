"""Loader rules: allowlist in code, cache-first, meta sidecar, redirects.

Every test is offline: network responses are stubbed or forbidden outright.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.config import Settings, get_corpus
from app.errors import AllowlistError, FetchError
from app.rag import loader
from app.rag.loader import (
    ensure_allowlisted,
    fetch_document,
    load_all,
    sha256_text,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CORPUS = get_corpus()
DOC = CORPUS.by_slug["hdfc_elss"]
FETCHED_AT = "2026-12-03T08:28:16+05:30"


class StubClient:
    """Minimal httpx.Client stand-in; records calls and returns queued responses."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    def get(self, url: str, **kwargs: object) -> httpx.Response:
        self.calls.append(url)
        if not self._responses:
            raise AssertionError(f"unexpected network call to {url}")
        return self._responses.pop(0)


class DenyRobots:
    def allowed(self, url: str) -> bool:
        return False


def _response(
    status: int = 200,
    *,
    text: str = "",
    headers: dict[str, str] | None = None,
    url: str = DOC.url,
) -> httpx.Response:
    return httpx.Response(
        status,
        text=text,
        headers=headers or {},
        request=httpx.Request("GET", url),
    )


@pytest.fixture
def temp_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Point the loader at a temporary data directory for this test only."""
    settings = Settings(data_dir=tmp_path)
    monkeypatch.setattr(loader, "settings", settings)
    return settings


def _write_cache(settings: Settings, doc, html: str) -> None:
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (settings.raw_dir / f"{doc.doc_id}.html").write_text(html, encoding="utf-8")
    meta = {
        "doc_id": doc.doc_id,
        "requested_url": doc.url,
        "final_url": doc.url,
        "status": 200,
        "fetched_at": FETCHED_AT,
        "content_hash": sha256_text(html),
        "bytes": len(html.encode("utf-8")),
    }
    (settings.raw_dir / f"{doc.doc_id}.meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


# --------------------------------------------------------------------------- #
# Allowlist
# --------------------------------------------------------------------------- #
def test_allowlist_rejects_sixth_groww_url() -> None:
    with pytest.raises(AllowlistError, match="allowlist"):
        ensure_allowlisted(
            "https://groww.in/mutual-funds/sbi-small-cap-fund-direct-growth"
        )


def test_allowlist_rejects_non_groww_host() -> None:
    with pytest.raises(AllowlistError, match="allowlist"):
        ensure_allowlisted(
            "https://example.com/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth"
        )


def test_allowlist_rejects_query_and_fragment() -> None:
    with pytest.raises(AllowlistError):
        ensure_allowlisted(DOC.url + "?ref=evil")
    with pytest.raises(AllowlistError):
        ensure_allowlisted(DOC.url + "#holdings")


def test_allowlist_accepts_trailing_slash() -> None:
    assert ensure_allowlisted(DOC.url + "/") == DOC.url + "/"


# --------------------------------------------------------------------------- #
# Cache-first
# --------------------------------------------------------------------------- #
def test_cache_hit_never_touches_network(
    temp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    html = (FIXTURES / f"{DOC.doc_id}.html").read_text(encoding="utf-8")
    _write_cache(temp_settings, DOC, html)

    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("network must not be used on a cache hit")

    monkeypatch.setattr(httpx.Client, "get", _boom)

    page = fetch_document(DOC)
    assert page.from_cache is True
    assert page.fetched_at == FETCHED_AT
    assert page.content_hash == sha256_text(html)
    assert page.final_url == DOC.url
    assert page.html == html


def test_cache_without_meta_falls_back_to_file_mtime(temp_settings: Settings) -> None:
    html = (FIXTURES / f"{DOC.doc_id}.html").read_text(encoding="utf-8")
    temp_settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (temp_settings.raw_dir / f"{DOC.doc_id}.html").write_text(html, encoding="utf-8")

    page = fetch_document(DOC)

    assert page.from_cache is True
    assert page.fetched_at.endswith("+05:30")
    assert page.content_hash == sha256_text(html)


def test_offline_build_reads_all_five_cached_pages(
    temp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    for doc in CORPUS.documents:
        html = (FIXTURES / f"{doc.doc_id}.html").read_text(encoding="utf-8")
        _write_cache(temp_settings, doc, html)

    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline build must not call the network")

    monkeypatch.setattr(httpx.Client, "get", _boom)

    pages = load_all(CORPUS.documents)
    assert [page.doc_id for page in pages] == [doc.doc_id for doc in CORPUS.documents]
    assert all(page.from_cache for page in pages)
    assert {page.fetched_at for page in pages} == {FETCHED_AT}


# --------------------------------------------------------------------------- #
# Fetch + write
# --------------------------------------------------------------------------- #
def test_refresh_writes_html_and_meta_sidecar(temp_settings: Settings) -> None:
    body = "<html><body>" + ("<p>HDFC ELSS fact.</p>" * 400) + "</body></html>"
    client = StubClient([_response(200, text=body)])

    page = fetch_document(DOC, refresh=True, client=client, robots=None)

    html_file = temp_settings.raw_dir / f"{DOC.doc_id}.html"
    meta_file = temp_settings.raw_dir / f"{DOC.doc_id}.meta.json"
    assert html_file.read_text(encoding="utf-8") == body
    assert page.from_cache is False

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["doc_id"] == DOC.doc_id
    assert meta["requested_url"] == DOC.url
    assert meta["final_url"] == DOC.url
    assert meta["status"] == 200
    assert meta["bytes"] == len(body.encode("utf-8"))
    assert meta["content_hash"] == page.content_hash
    assert meta["fetched_at"].endswith("+05:30")


def test_redirect_off_allowlist_fails_without_writing(temp_settings: Settings) -> None:
    response = _response(
        302,
        headers={"location": "https://groww.in/mutual-funds/sbi-small-cap-fund-direct-growth"},
    )
    client = StubClient([response])

    with pytest.raises(AllowlistError, match="allowlist"):
        fetch_document(DOC, refresh=True, client=client, robots=None)

    assert not (temp_settings.raw_dir / f"{DOC.doc_id}.html").exists()
    assert not (temp_settings.raw_dir / f"{DOC.doc_id}.meta.json").exists()


def test_robots_disallow_blocks_fetch(temp_settings: Settings) -> None:
    client = StubClient([])

    with pytest.raises(AllowlistError, match="robots"):
        fetch_document(DOC, refresh=True, client=client, robots=DenyRobots())

    assert client.calls == []
    assert not (temp_settings.raw_dir / f"{DOC.doc_id}.html").exists()


def test_short_body_fails_without_writing(temp_settings: Settings) -> None:
    client = StubClient([_response(200, text="<html><body>JS shell</body></html>")])

    with pytest.raises(FetchError, match="too short"):
        fetch_document(DOC, refresh=True, client=client, robots=None)

    assert not (temp_settings.raw_dir / f"{DOC.doc_id}.html").exists()


def test_retries_then_succeeds(
    temp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loader.time, "sleep", lambda _seconds: None)
    body = "<html><body>" + ("<p>fact</p>" * 1000) + "</body></html>"
    client = StubClient([_response(500), _response(200, text=body)])

    page = fetch_document(DOC, refresh=True, client=client, robots=None)

    assert page.status == 200
    assert len(client.calls) == 2
    assert (temp_settings.raw_dir / f"{DOC.doc_id}.html").exists()
