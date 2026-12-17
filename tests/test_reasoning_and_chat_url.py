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
    with serve(lambda _: Reply.json({"error": "no"}, status=403)) as srv:
        ep = LLMEndpoint(id="m", model="m", chat_url=srv.base_url + "/x/${BM_TOKEN}:rawPredict", params=_params(), backoff=BACKOFF)
        monkeypatch.setenv("BM_TOKEN", "SECRET-AAAA")
        first = await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=sink)
        monkeypatch.setenv("BM_TOKEN", "SECRET-BBBB")
        again = await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=sink, dry_run=True)
    (obs,) = buttermilk.ObservationSink(sink).read_observations_sync()
    assert "SECRET" not in (obs.error_message or "")
    assert "${BM_TOKEN}" in (obs.error_message or "")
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


def test_chat_url_with_an_explicit_base_url_is_refused_even_if_it_equals_the_default() -> None:
    with pytest.raises(ValidationError, match="mutually exclusive"):
        LLMEndpoint(id="m", model="m", base_url="https://openrouter.ai/api/v1", chat_url="http://a/chat", params=_params())


async def test_chat_url_endpoint_survives_config_round_trips(tmp_path: Path) -> None:
    """The exclusivity check uses fields the user set, so re-validating a dumped config must not trip it."""
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = CollectConfig.model_validate(
            {
                "corpus": "c.jsonl",
                "sink": str(tmp_path / "o.jsonl"),
                "endpoints": [{"id": "m", "model": "m", "chat_url": srv.base_url + "/chat", "params": {"temperature": 0, "max_tokens": 4}}],
            }
        )
        from_instance = await buttermilk.collect(cfg, records=RECORDS, dry_run=True)
        yaml_path = tmp_path / "buttermilk.yaml"
        yaml_path.write_text(
            f'corpus: c.jsonl\nsink: o.jsonl\nparams: {{temperature: 0, max_tokens: 4}}\nendpoints:\n  - {{id: m, model: m, chat_url: "{srv.base_url}/chat"}}\n',
            encoding="utf-8",
        )
        from_yaml = await buttermilk.collect(yaml_path, records=RECORDS, dry_run=True)
        assert buttermilk.load_config(yaml_path).endpoints[0].chat_url == srv.base_url + "/chat"
    assert from_instance.manifest.endpoints["m"].chat_url == from_yaml.manifest.endpoints["m"].chat_url == srv.base_url + "/chat"


async def test_openrouter_provider_check_uses_the_resolved_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-0000")
    monkeypatch.setenv("BM_CHAT_URL", "https://openrouter.ai/api/v1/chat/completions")
    routed = LLMEndpoint(id="m", model="m", chat_url="${BM_CHAT_URL}", provider=buttermilk.OpenRouterProviderConfig(zdr=True), params=_params())
    res = await buttermilk.collect(records=RECORDS, endpoints=[routed], sink=tmp_path / "o.jsonl", dry_run=True)
    assert res.manifest.endpoints["m"].openrouter_provider == {"zdr": True}

    monkeypatch.setenv("BM_CHAT_URL", "https://SECRET-host.example/chat")
    with pytest.raises(ValueError, match=r"OpenRouter 'provider'.*\$\{BM_CHAT_URL\}") as info:
        await buttermilk.collect(records=RECORDS, endpoints=[routed], sink=tmp_path / "o.jsonl", dry_run=True)
    assert "SECRET" not in str(info.value)


@pytest.mark.parametrize("field", ["chat_url", "base_url"])
async def test_fragment_in_a_resolved_url_fails_at_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    monkeypatch.setenv("BM_URL", "http://127.0.0.1:9/v1#SECRET-frag")
    ep = LLMEndpoint(id="m", model="m", params=_params(), **{field: "${BM_URL}"})
    with pytest.raises(ValueError, match="fragment") as info:
        await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=tmp_path / "o.jsonl", dry_run=True)
    assert "SECRET" not in str(info.value)
