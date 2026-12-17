# SPDX-License-Identifier: GPL-3.0-or-later
"""GenerationParams.reasoning_effort and LLMEndpoint.chat_url: wire format, manifest, identity, and secrets."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record
from buttermilk.adapters.openai import OpenAIAdapter
from buttermilk.config import CollectConfig, export_config_schema
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio
RECORDS = [Record(record_id="a", content="x")]
BACKOFF = BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1)


def _params(**kwargs: object) -> GenerationParams:
    return GenerationParams(temperature=0.0, max_tokens=8, **kwargs)  # type: ignore[arg-type]


async def test_reasoning_effort_is_absent_unless_set(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        ep = LLMEndpoint(id="m", model="vendor/m", base_url=srv.base_url, params=_params(), backoff=BACKOFF)
        res = await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=tmp_path / "o.jsonl")
        body = srv.requests[0].json()
    assert "reasoning_effort" not in body
    assert "reasoning" not in body
    assert "reasoning_effort" not in res.manifest.endpoints["m"].explicit_generation_params  # type: ignore[operator]


async def test_reasoning_effort_is_sent_recorded_and_part_of_identity(tmp_path: Path) -> None:
    sink = tmp_path / "o.jsonl"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        plain = LLMEndpoint(id="m", model="vendor/m", base_url=srv.base_url, params=_params(), backoff=BACKOFF)
        medium = LLMEndpoint(id="m", model="vendor/m", base_url=srv.base_url, params=_params(reasoning_effort="medium"), backoff=BACKOFF)
        first = await buttermilk.collect(records=RECORDS, endpoints=[medium], sink=sink)
        body = srv.requests[0].json()
        with pytest.raises(ValueError, match="changed"):
            await buttermilk.collect(records=RECORDS, endpoints=[plain], sink=sink, dry_run=True)
    assert body["reasoning_effort"] == "medium"
    assert "reasoning" not in body
    assert first.manifest.endpoints["m"].explicit_generation_params["reasoning_effort"] == "medium"  # type: ignore[index]


def test_reasoning_effort_uses_openrouters_reasoning_object() -> None:
    """OpenRouter takes reasoning.effort, not a top-level reasoning_effort (openrouter.ai/docs, reasoning tokens guide)."""
    ep = LLMEndpoint(id="m", model="vendor/m", params=_params(reasoning_effort="high"))
    payload = OpenAIAdapter(ep, params=ep.params).build_payload(Record(record_id="a", content="x"), None)  # type: ignore[arg-type]
    assert payload["reasoning"] == {"effort": "high"}
    assert "reasoning_effort" not in payload


def test_reasoning_effort_rejects_unknown_values_and_has_no_default() -> None:
    with pytest.raises(ValidationError, match="reasoning_effort"):
        _params(reasoning_effort="medum")
    assert GenerationParams(temperature=0, max_tokens=1).reasoning_effort is None
    props = export_config_schema()["$defs"]["GenerationParams"]["properties"]
    assert "reasoning_effort" in props


async def test_chat_url_posts_to_the_exact_url_and_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BM_PROJECT", "SECRET-PROJECT")
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        template = srv.base_url + "/v1/projects/${BM_PROJECT}/models/m:rawPredict"
        ep = LLMEndpoint(id="m", model="m", chat_url=template, params=_params(), backoff=BACKOFF)
        res = await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=tmp_path / "o.jsonl")
        assert srv.requests[0].path == "/v1/projects/SECRET-PROJECT/models/m:rawPredict"
    resolved = res.manifest.endpoints["m"]
    assert (resolved.chat_url, resolved.base_url) == (template, None)
    assert res.ok_count == 1
    assert "SECRET" not in res.manifest.model_dump_json()


async def test_chat_url_errors_are_redacted_and_rotation_keeps_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sink = tmp_path / "o.jsonl"
    # The platform's message echoes the path, so the resolved token reaches error_message and must be redacted.
    with serve(lambda req: Reply.json({"error": f"no route {req.path}"}, status=403)) as srv:
        ep = LLMEndpoint(id="m", model="m", chat_url=srv.base_url + "/x/${BM_TOKEN}:rawPredict", params=_params(), backoff=BACKOFF)
        monkeypatch.setenv("BM_TOKEN", "SECRET-AAAA")
        first = await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=sink)
        monkeypatch.setenv("BM_TOKEN", "SECRET-BBBB")
        again = await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=sink, dry_run=True)
    (obs,) = buttermilk.ObservationSink(sink).read_observations_sync()
    assert "SECRET" not in (obs.error_message or "")
    assert obs.error_message == "no route /x/${BM_TOKEN}:rawPredict"
    assert first.manifest.endpoints["m"].config_hash == again.manifest.endpoints["m"].config_hash


async def test_chat_url_and_base_url_identities_differ(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        a = LLMEndpoint(id="m", model="m", base_url=srv.base_url, params=_params(), backoff=BACKOFF)
        b = LLMEndpoint(id="m", model="m", chat_url=srv.base_url + "/chat/completions", params=_params(), backoff=BACKOFF)
        ra = await buttermilk.collect(records=RECORDS, endpoints=[a], sink=tmp_path / "o.jsonl", dry_run=True)
        rb = await buttermilk.collect(records=RECORDS, endpoints=[b], sink=tmp_path / "o.jsonl", dry_run=True)
    assert ra.manifest.endpoints["m"].config_hash != rb.manifest.endpoints["m"].config_hash


def test_chat_url_is_mutually_exclusive_with_base_url() -> None:
    with pytest.raises(ValidationError, match="mutually exclusive"):
        LLMEndpoint(id="m", model="m", base_url="http://a/v1", chat_url="http://a/v1/chat/completions", params=_params())
    with pytest.raises(ValidationError, match="mutually exclusive"):
        CollectConfig.model_validate(
            {
                "corpus": "c",
                "sink": "s",
                "params": {"temperature": 0, "max_tokens": 1},
                "endpoints": [{"id": "m", "model": "m", "base_url": "http://a/v1", "chat_url": "http://a/x"}],
            }
        )


async def test_chat_url_is_not_treated_as_openrouter_unless_its_host_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        ep = LLMEndpoint(id="m", model="m", chat_url=srv.base_url + "/chat", params=_params(reasoning_effort="low"), backoff=BACKOFF)
        res = await buttermilk.collect(
            records=RECORDS, endpoints=[ep], sink=tmp_path / "o.jsonl", provider=buttermilk.OpenRouterProviderConfig(zdr=True)
        )
        body = srv.requests[0].json()
    assert res.ok_count == 1  # no OPENROUTER_API_KEY demanded
    assert "provider" not in body
    assert body["reasoning_effort"] == "low"
    assert res.manifest.endpoints["m"].openrouter_provider is None
    with pytest.raises(ValidationError, match="OpenRouter"):
        LLMEndpoint(id="m", model="m", chat_url="http://a/chat", provider=buttermilk.OpenRouterProviderConfig(zdr=True), params=_params())
    on_or = LLMEndpoint(id="m", model="m", chat_url="https://openrouter.ai/api/v1/chat/completions", params=_params())
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        await buttermilk.collect(records=RECORDS, endpoints=[on_or], sink=tmp_path / "p.jsonl", dry_run=True)


@pytest.mark.parametrize("url", ["http://a/x#frag", "ftp://a/x", "a/x"])
async def test_unusable_chat_url_fails_at_setup(tmp_path: Path, url: str) -> None:
    async def _setup() -> None:
        ep = LLMEndpoint(id="m", model="m", chat_url=url, params=_params())
        await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=tmp_path / "o.jsonl", dry_run=True)

    with pytest.raises(ValueError, match="chat_url"):
        await _setup()


async def test_http_endpoint_manifests_have_no_chat_url(tmp_path: Path) -> None:
    """chat_url is an LLMEndpoint field only; http_endpoint wrappers keep their own URL handling."""

    async def fn(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
        return {"ok": True}

    res = await buttermilk.collect(records=RECORDS, endpoints=[buttermilk.http_endpoint(fn)], sink=tmp_path / "o.jsonl")
    assert res.manifest.endpoints["fn"].chat_url is None
