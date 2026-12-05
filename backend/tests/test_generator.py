"""P5b — Groq client, retry/fallback, parser, and generation tests (mocked)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from app.errors import GenerationError
from app.models.schemas import RetrievedChunk, SectionName
from app.rag.generator import GroqClient, generate, parse_content


def _chunk(
    chunk_id: str = "hdfc_elss::lock_in::0",
    *,
    score: float = 0.9,
    text: str = "ELSS lock-in: 3 years.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="hdfc_elss",
        fund_slug="hdfc_elss",
        fund_name="HDFC ELSS Tax Saver Fund Direct Plan Growth",
        section=SectionName.lock_in,
        section_title="Lock In",
        text=text,
        url="https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        source_domain="groww.in",
        fetched_at="2026-12-03T09:00:00+05:30",
        nav_date="2026-12-02",
        ordinal=0,
        score=score,
    )


def _response(content: str, *, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20},
    }


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError("error", request=request, response=response)


class ScriptedClient:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        response_format: bool = True,
    ) -> dict[str, Any]:
        self.calls.append((model, messages))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_json_success_filters_unknown_chunk_ids() -> None:
    content = json.dumps(
        {
            "answered": True,
            "answer": "HDFC ELSS Tax Saver Fund Direct Plan Growth has a lock-in of 3 years.",
            "used_chunk_ids": ["hdfc_elss::lock_in::0", "bogus"],
            "confidence": 0.93,
        }
    )
    client = ScriptedClient([_response(content)])
    result = asyncio.run(
        generate("What is the ELSS lock-in?", [_chunk()], client=client, retry_delay_s=0)
    )
    assert result.answered is True
    assert result.used_chunk_ids == ["hdfc_elss::lock_in::0"]
    assert result.parse_mode == "json"
    assert result.confidence == 0.93
    assert result.model_used


def test_regex_parse_of_wrapped_json() -> None:
    content = (
        "Sure — here is the JSON:\n"
        '{"answered": true, "answer": "The lock-in is 3 years.", '
        '"used_chunk_ids": ["hdfc_elss::lock_in::0"], "confidence": 0.8}\n'
        "Thanks."
    )
    client = ScriptedClient([_response(content)])
    result = asyncio.run(generate("lock-in?", [_chunk()], client=client, retry_delay_s=0))
    assert result.parse_mode == "regex"
    assert result.answer == "The lock-in is 3 years."


def test_plain_text_fallback_uses_top_chunk() -> None:
    client = ScriptedClient([_response("The lock-in is 3 years.")])
    result = asyncio.run(generate("lock-in?", [_chunk()], client=client, retry_delay_s=0))
    assert result.parse_mode == "plain"
    assert result.used_chunk_ids == ["hdfc_elss::lock_in::0"]


def test_missing_confidence_defaults_to_half() -> None:
    content = json.dumps(
        {
            "answered": True,
            "answer": "The lock-in is 3 years.",
            "used_chunk_ids": ["hdfc_elss::lock_in::0"],
        }
    )
    client = ScriptedClient([_response(content)])
    result = asyncio.run(generate("lock-in?", [_chunk()], client=client, retry_delay_s=0))
    assert result.confidence == 0.5


def test_429_retries_primary_then_succeeds() -> None:
    content = json.dumps(
        {
            "answered": True,
            "answer": "The lock-in is 3 years.",
            "used_chunk_ids": ["hdfc_elss::lock_in::0"],
            "confidence": 0.9,
        }
    )
    client = ScriptedClient([_http_error(429), _response(content)])
    result = asyncio.run(
        generate(
            "lock-in?",
            [_chunk()],
            client=client,
            models=["primary", "fallback"],
            retry_delay_s=0,
        )
    )
    assert len(client.calls) == 2
    assert all(model == "primary" for model, _ in client.calls)
    assert result.model_used == "primary"


def test_primary_failure_uses_fallback_model() -> None:
    content = json.dumps(
        {
            "answered": True,
            "answer": "The lock-in is 3 years.",
            "used_chunk_ids": ["hdfc_elss::lock_in::0"],
            "confidence": 0.9,
        }
    )
    client = ScriptedClient([_http_error(429), _http_error(503), _response(content)])
    result = asyncio.run(
        generate(
            "lock-in?",
            [_chunk()],
            client=client,
            models=["primary", "fallback"],
            retry_delay_s=0,
        )
    )
    assert [model for model, _ in client.calls] == ["primary", "primary", "fallback"]
    assert result.model_used == "fallback"


def test_all_models_fail_raises_generation_error() -> None:
    client = ScriptedClient([_http_error(429), _http_error(429), _http_error(500)])
    with pytest.raises(GenerationError):
        asyncio.run(
            generate(
                "lock-in?",
                [_chunk()],
                client=client,
                models=["primary", "fallback"],
                retry_delay_s=0,
            )
        )


def test_timeout_is_retryable() -> None:
    content = json.dumps(
        {
            "answered": True,
            "answer": "The lock-in is 3 years.",
            "used_chunk_ids": ["hdfc_elss::lock_in::0"],
            "confidence": 0.9,
        }
    )
    client = ScriptedClient([httpx.ReadTimeout("timed out"), _response(content)])
    result = asyncio.run(generate("lock-in?", [_chunk()], client=client, retry_delay_s=0))
    assert len(client.calls) == 2
    assert result.answered is True


def test_generate_requires_chunks() -> None:
    with pytest.raises(GenerationError):
        asyncio.run(generate("lock-in?", [], client=ScriptedClient([]), retry_delay_s=0))


def test_parse_content_rejects_empty() -> None:
    with pytest.raises(GenerationError):
        parse_content("", context_ids=set(), top_chunk_id=None)


def test_parse_content_answered_false_clears_ids() -> None:
    answered, answer, used, confidence, mode = parse_content(
        json.dumps(
            {
                "answered": False,
                "answer": "",
                "used_chunk_ids": ["hdfc_elss::lock_in::0"],
                "confidence": 0.2,
            }
        ),
        context_ids={"hdfc_elss::lock_in::0"},
        top_chunk_id="hdfc_elss::lock_in::0",
    )
    assert answered is False
    assert answer == ""
    assert used == []
    assert confidence == 0.2
    assert mode == "json"


def test_parse_content_uses_top_chunk_when_ids_missing() -> None:
    answered, answer, used, _, _ = parse_content(
        json.dumps({"answered": True, "answer": "The lock-in is 3 years."}),
        context_ids={"hdfc_elss::lock_in::0"},
        top_chunk_id="hdfc_elss::lock_in::0",
    )
    assert answered is True
    assert used == ["hdfc_elss::lock_in::0"]


def test_groq_client_payload_and_headers() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json=_response(
                json.dumps(
                    {
                        "answered": True,
                        "answer": "The lock-in is 3 years.",
                        "used_chunk_ids": ["hdfc_elss::lock_in::0"],
                        "confidence": 0.9,
                    }
                )
            ),
        )

    client = GroqClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    payload = asyncio.run(
        client.chat(
            [{"role": "user", "content": "lock-in?"}],
            "qwen/qwen3.8-27b",
        )
    )
    assert payload["choices"]
    assert captured["auth"] == "Bearer test-key"
    assert captured["json"]["temperature"] == 0.1
    assert captured["json"]["max_tokens"] == 350
    assert captured["json"]["response_format"] == {"type": "json_object"}
    assert captured["json"]["model"] == "qwen/qwen3.8-27b"


def test_groq_client_without_key_raises() -> None:
    client = GroqClient(api_key="")
    with pytest.raises(GenerationError):
        asyncio.run(client.chat([{"role": "user", "content": "x"}], "model"))
