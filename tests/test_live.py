# SPDX-License-Identifier: GPL-3.0-or-later
"""Opt-in live smoke test against a real OpenAI-compatible endpoint. Makes real, billed calls.

Skipped unless all of these are set (model and parameters are the caller's choice, never defaults):

    BM_LIVE_BASE_URL     OpenAI-compatible base URL (the client POSTs to <base>/chat/completions)
    BM_LIVE_TOKEN        bearer token / API key, read only from the environment
    BM_LIVE_MODELS       comma-separated model ids served by that endpoint
    BM_LIVE_TEMPERATURE  generation temperature
    BM_LIVE_MAX_TOKENS   generation max_tokens

Run with: uv run pytest tests/test_live.py -m live
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint

REQUIRED = ("BM_LIVE_BASE_URL", "BM_LIVE_TOKEN", "BM_LIVE_MODELS", "BM_LIVE_TEMPERATURE", "BM_LIVE_MAX_TOKENS")
pytestmark = [
    pytest.mark.live,
    pytest.mark.anyio,
    pytest.mark.skipif(not all(os.environ.get(k) for k in REQUIRED), reason=f"live test needs {', '.join(REQUIRED)}"),
]
LABEL = "LIVE_REFERENCE_LABEL_d41c"


class _RecordingTransport(httpx.AsyncBaseTransport):
    """Pass-through network transport that keeps a copy of each outgoing request body."""

    def __init__(self) -> None:
        self._inner = httpx.AsyncHTTPTransport()
        self.bodies: list[bytes] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(request.content)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _endpoints() -> list[LLMEndpoint]:
    params = GenerationParams(temperature=float(os.environ["BM_LIVE_TEMPERATURE"]), max_tokens=int(os.environ["BM_LIVE_MAX_TOKENS"]))
    return [
        LLMEndpoint(
            id=f"live_{i}",
            model=model.strip(),
            base_url=os.environ["BM_LIVE_BASE_URL"],
            api_key="${BM_LIVE_TOKEN}",
            params=params,
            backoff=BackoffConfig(initial_delay_s=1.0, max_delay_s=10.0, max_attempts=3, timeout_s=120.0),
        )
        for i, model in enumerate(os.environ["BM_LIVE_MODELS"].split(","))
    ]


async def test_live_completion_capture_and_reference_isolation(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "".join(
            json.dumps({"record_id": f"live{i}", "content": text, "gold": {"label": LABEL}}) + "\n"
            for i, text in enumerate(["The sky is blue.", "Cats purr."])
        ),
        encoding="utf-8",
    )
    transport = _RecordingTransport()
    endpoints = _endpoints()
    res = await buttermilk.collect(
        corpus=str(corpus),
        endpoints=endpoints,
        sink=tmp_path / "obs.jsonl",
        reference_fields=["gold"],
        system_prompt="Engineering smoke test. Reply with one word.",
        prompts=["Topic of: {{ content }}"],
        transport=transport,
    )
    assert res.error_count == 0, [o.error_message for o in buttermilk.ObservationSink(tmp_path / "obs.jsonl").read_observations_sync(status="error")]
    assert res.ok_count == 2 * len(endpoints)
    assert len(transport.bodies) == res.ok_count
    assert all(LABEL.encode() not in body and b"gold" not in body for body in transport.bodies)
    for obs in res.read_observations():
        assert isinstance(obs.raw_response, dict)
        assert obs.raw_response.get("choices")
        assert obs.usage == obs.raw_response.get("usage")
        # Real usage shapes must read cleanly into token counts.
        assert obs.tokens is not None, obs.usage
        assert obs.cost is not None
        assert obs.cost.reason not in {"usage_unreadable", "usage_inconsistent"}, obs.usage
        assert os.environ["BM_LIVE_TOKEN"] not in obs.model_dump_json()
