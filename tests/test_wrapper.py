# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate 2 unit tests for buttermilk.wrapper using httpx.MockTransport."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from buttermilk.adapters.openai import OpenAIAdapter
from buttermilk.config import BackoffConfig, GenerationParams, LLMEndpoint
from buttermilk.schemas import ExecutionEnvMetadata, Record, ResolvedEndpoint, RunManifest
from buttermilk.wrapper import ObservableWrapper, http_endpoint

pytestmark = pytest.mark.anyio


def _manifest() -> RunManifest:
    return RunManifest(
        manifest_id="man_1",
        run_id="run_1",
        created_at=datetime.now(tz=UTC),
        buttermilk_version="2.0.0",
        study_git_sha="deadbeef",
        uv_lock_hash="cafebabe",
        endpoints={
            "ep1": ResolvedEndpoint(
                endpoint_kind="llm",
                adapter="openai_compatible",
                base_url="https://openrouter.ai/api/v1",
                model_or_path="openai/fast",
                config_hash="0" * 64,
            )
        },
        execution_env=ExecutionEnvMetadata(
            runner_type="local",
            concurrency=2,
            backoff={"initial_delay_s": 0.01, "max_delay_s": 0.05, "max_attempts": 2},
            python_version="3.11.2",
            os_platform="Linux",
        ),
    )


async def test_wrapper_llm_retries_and_preserves_http_status_error_raw_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers["Authorization"] == "Bearer secret-key"
        if attempts == 1:
            return httpx.Response(429, json={"error": {"code": 429, "message": "rate limited"}})
        return httpx.Response(
            200,
            json={
                "id": "or-ok",
                "model": "openai/fast",
                "choices": [{"message": {"content": '{"score": 1}'}}],
                "usage": {"total_tokens": 15},
            },
        )

    ep = LLMEndpoint(
        id="fast",
        model="openai/fast",
        params=GenerationParams(temperature=0.0, max_tokens=32),
        backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.01, max_attempts=3),
    )
    adapter = OpenAIAdapter(ep, params=ep.params)
    wrapper = ObservableWrapper(
        endpoint_id=ep.id,
        endpoint_kind="llm",
        model_alias=ep.id,
        base_url=ep.base_url,
        provider_model_id=ep.model,
        backoff=ep.backoff,
        adapter=adapter,
        api_key="secret-key",
    )
    rec = Record(record_id="r1", content="Hello")

    async def no_sleep(_: float) -> None:
        return None

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        obs = await wrapper.call(
            rec,
            _manifest(),
            client=client,
            system_block="Sys",
            prompt_id="p.j2",
            prompt_template="{{ content }}",
            output_schema={"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]},
            request_hash="a" * 64,
            sleep_fn=no_sleep,
        )

    assert obs.status == "ok"
    assert obs.attempt == 2
    assert obs.parsed_output == {"score": 1}
    assert obs.raw_response == {
        "id": "or-ok",
        "model": "openai/fast",
        "choices": [{"message": {"content": '{"score": 1}'}}],
        "usage": {"total_tokens": 15},
    }


async def test_http_endpoint_captures_error_payload_and_env_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COTS_KEY", "cots-secret-123")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Api-Key"] == "cots-secret-123"
        body = json.loads(request.content.decode("utf-8"))
        assert "ground_truth" not in json.dumps(body)
        return httpx.Response(400, json={"error": "bad_request", "detail": "synthetic failure"})

    async def cots_fn(rec: Record, http: httpx.AsyncClient) -> dict[str, object]:
        return (await http.post("https://cots.test/analyze", json={"text": rec.content})).raise_for_status().json()

    ep = http_endpoint(
        cots_fn,
        endpoint_kind="cots",
        headers={"X-Api-Key": "${COTS_KEY}"},
        reference_fields=("ground_truth",),
        backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.01, max_attempts=2),
    )
    assert ep.endpoint_id == "cots_fn"
    assert ep.endpoint_kind == "cots"
    assert ep.model_alias == "cots_fn"
    assert ep.provider_model_id == "cots_fn"

    rec = Record(record_id="r1", content="Check me")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        obs = await ep.call(rec, _manifest(), client=client)

    assert obs.status == "error"
    assert (obs.error_class, obs.error_type, obs.http_status, obs.error_message) == ("http", "400", 400, "bad_request")
    assert obs.raw_response == {"error": "bad_request", "detail": "synthetic failure"}
    assert obs.request_hash is None
    assert obs.criterion is None
