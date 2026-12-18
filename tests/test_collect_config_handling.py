# SPDX-License-Identifier: GPL-3.0-or-later
"""collect() given a loaded config, custom wrappers and records behaves like the CLI path and the corpus path."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

import buttermilk
from buttermilk import BackoffConfig, CollectConfig, GenerationParams, LLMEndpoint, Record
from buttermilk.wrapper import ObservableWrapper
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio
RECORDS = [Record(record_id=f"r{i}", content="x") for i in range(3)]


def _yaml(path: Path, base_url: str, extra: str = "") -> Path:
    cfg = path / "buttermilk.yaml"
    cfg.write_text(
        "corpus: c.jsonl\nsink: out.jsonl\nbackoff: { initial_delay_s: 0.001, max_attempts: 1 }\n"
        "params: { temperature: 0.0, max_tokens: 8 }\n"
        f"endpoints:\n  - id: m\n    model: vendor/m\n    base_url: {base_url}/v1/?key=${{GW_KEY}}\n    api_key: ${{GW_TOKEN}}\n"
        '    headers: { X-Tok: "${GW_HDR}" }\n' + extra,
        encoding="utf-8",
    )
    return cfg


async def test_loaded_config_and_yaml_path_give_the_same_manifest_endpoint_and_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GW_KEY", "URL-SECRET")
    monkeypatch.setenv("GW_TOKEN", "TOKEN-SECRET")
    monkeypatch.setenv("GW_HDR", "HDR-SECRET")
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg_path = _yaml(tmp_path, srv.base_url)
        via_path = await buttermilk.collect(cfg_path, records=RECORDS, sink=tmp_path / "a.jsonl")
        loaded = buttermilk.load_config(cfg_path)
        via_load = await buttermilk.collect(loaded, records=RECORDS, sink=tmp_path / "b.jsonl")
    a, b = via_path.manifest.endpoints["m"], via_load.manifest.endpoints["m"]
    assert a == b
    assert a.config_hash == b.config_hash
    dumped = via_load.manifest.model_dump_json()
    for secret in ("URL-SECRET", "TOKEN-SECRET", "HDR-SECRET"):
        assert secret not in dumped
    assert "${GW_KEY}" in (b.base_url or "")


async def test_rotating_a_token_does_not_break_backfill_for_a_loaded_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GW_KEY", "one")
    monkeypatch.setenv("GW_TOKEN", "t")
    monkeypatch.setenv("GW_HDR", "h")
    sink = tmp_path / "o.jsonl"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg_path = _yaml(tmp_path, srv.base_url)
        await buttermilk.collect(buttermilk.load_config(cfg_path), records=RECORDS, sink=sink)
        monkeypatch.setenv("GW_KEY", "two")
        again = await buttermilk.collect(buttermilk.load_config(cfg_path), records=RECORDS, sink=sink)
    assert again.skipped_backfill == len(RECORDS)


async def test_loaded_config_still_resolves_secrets_at_call_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GW_KEY", "URL-SECRET")
    monkeypatch.setenv("GW_TOKEN", "TOKEN-SECRET")
    monkeypatch.setenv("GW_HDR", "HDR-SECRET")
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = buttermilk.load_config(_yaml(tmp_path, srv.base_url))
        await buttermilk.collect(cfg, records=RECORDS[:1], sink=tmp_path / "o.jsonl")
        req = srv.requests[0]
    assert req.path.endswith("?key=URL-SECRET")
    assert req.headers["authorization"] == "Bearer TOKEN-SECRET"
    assert req.headers["x-tok"] == "HDR-SECRET"


def test_load_config_still_rejects_bad_placeholder_syntax_in_secret_fields(tmp_path: Path) -> None:
    cfg = _yaml(tmp_path, "http://x").read_text().replace("${GW_TOKEN}", "${gw_token}")
    (tmp_path / "bad.yaml").write_text(cfg, encoding="utf-8")
    with pytest.raises(ValueError, match="placeholder"):
        buttermilk.load_config(tmp_path / "bad.yaml")


async def test_custom_wrapper_keeps_every_constructor_argument(tmp_path: Path) -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=chat_completion("ok"))

    adapter = buttermilk.OpenAIAdapter(
        LLMEndpoint(id="c", model="vendor/m", base_url="http://llm.test/v1"), params=GenerationParams(temperature=0.0, max_tokens=8)
    )
    wrapper = ObservableWrapper(
        endpoint_id="c",
        endpoint_kind="llm",
        model_alias="c",
        base_url="http://llm.test/v1",
        provider_model_id="vendor/m",
        adapter=adapter,
        api_key="KEY-123",
        redactions={"[x]": "REDACTME"},
    )
    res = await buttermilk.collect(
        records=RECORDS[:1],
        endpoints=[wrapper],
        sink=tmp_path / "o.jsonl",
        params=GenerationParams(temperature=0.0, max_tokens=8),
        backoff=BackoffConfig(initial_delay_s=0.001, max_attempts=1),
        transport=httpx.MockTransport(handler),
    )
    assert res.ok_count == 1
    assert sent[0].headers["authorization"] == "Bearer KEY-123"


async def test_custom_wrapper_only_with_per_endpoint_params_in_a_collect_config(tmp_path: Path) -> None:
    async def fn(_: Record, __: httpx.AsyncClient) -> dict[str, object]:
        return {"ok": True}

    cfg = CollectConfig(
        corpus="c.jsonl",
        sink=str(tmp_path / "o.jsonl"),
        endpoints=[LLMEndpoint(id="e", model="vendor/m", params=GenerationParams(temperature=0.0, max_tokens=8))],
    )
    assert cfg.params is None
    wrapper = buttermilk.http_endpoint(fn, endpoint_id="rest1")
    res = await buttermilk.collect(cfg, records=RECORDS[:1], endpoints=[wrapper])
    assert res.ok_count == 1


@pytest.mark.parametrize(
    ("kwargs", "match"), [({"limit": -1}, "limit"), ({"shard_index": 5, "shard_count": 2}, "shard_index"), ({"shard_count": 0}, "shard_count")]
)
async def test_records_path_validates_limit_and_shard_like_the_corpus_path(tmp_path: Path, kwargs: dict[str, int], match: str) -> None:
    ep = LLMEndpoint(id="m", model="vendor/m", base_url="http://x.test/v1", params=GenerationParams(temperature=0.0, max_tokens=8))
    with pytest.raises(ValueError, match=match):
        await buttermilk.collect(records=RECORDS, endpoints=[ep], sink=tmp_path / "o.jsonl", dry_run=True, **kwargs)


async def test_endpoint_prompt_text_is_not_env_resolved_like_top_level_text(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        ep = LLMEndpoint(
            id="m",
            model="vendor/m",
            base_url=srv.base_url,
            params=GenerationParams(temperature=0.0, max_tokens=8),
            system_prompt="Use the literal ${NOT_SET_ANYWHERE} syntax.",
        )
        res = await buttermilk.collect(
            records=RECORDS[:1], endpoints=[ep], sink=tmp_path / "o.jsonl", backoff=BackoffConfig(initial_delay_s=0.001, max_attempts=1)
        )
        assert "${NOT_SET_ANYWHERE}" in srv.requests[0].body.decode()
    assert res.ok_count == 1
