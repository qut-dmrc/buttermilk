# SPDX-License-Identifier: GPL-3.0-or-later
"""Editing a config object in place before collect() must take effect, including edits to defaulted fields.

Pydantic does not mark a defaulted field as set when it is mutated in place (list.append, dict item, nested
attribute), so any round trip that keeps only the fields the user set would silently drop these edits; for
reference_fields that sends the label to the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import buttermilk
from buttermilk import GenerationParams, LLMEndpoint
from buttermilk.config import CollectConfig, load_config, resolve_config_env
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio
GOLD = "GOLD-LABEL-7f3a"
PARAMS = GenerationParams(temperature=0.0, max_tokens=8)


def _corpus(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.jsonl"
    path.write_text(json.dumps({"id": "a", "text": "speech a", "gold": GOLD}) + "\n", encoding="utf-8")
    return path


def _config(tmp_path: Path, base_url: str) -> CollectConfig:
    return CollectConfig(
        corpus={"uri": str(_corpus(tmp_path)), "id_field": "id", "content_field": "text"},  # type: ignore[arg-type]
        sink=str(tmp_path / "obs.jsonl"),
        prompts=["{{ content }} {{ metadata }}"],
        params=PARAMS,
        endpoints=[LLMEndpoint(id="m", model="vendor/m", base_url=base_url)],
    )


async def test_reference_field_appended_to_a_config_in_place_never_reaches_the_wire(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = _config(tmp_path, srv.base_url)
        cfg.reference_fields.append("gold")
        res = await buttermilk.collect(cfg)
        bodies = [r.body.decode("utf-8") for r in srv.requests]
    assert res.ok_count == 1
    assert bodies
    assert all(GOLD not in b and "speech a" in b for b in bodies)
    assert res.manifest.endpoints["m"].reference_fields == ["gold"]


async def test_reference_field_appended_in_place_survives_env_resolution(tmp_path: Path) -> None:
    cfg = _config(tmp_path, "http://127.0.0.1:9/v1")
    cfg.reference_fields.append("gold")
    cfg.endpoints[0].headers["X-Probe"] = "yes"
    resolved = resolve_config_env(cfg, env={})
    assert resolved.reference_fields == ["gold"]
    assert resolved.endpoints[0].headers == {"X-Probe": "yes"}


async def test_in_place_backoff_edits_on_a_config_take_effect(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json({"error": "boom"}, status=500)) as srv:
        cfg = _config(tmp_path, srv.base_url)
        cfg.backoff.initial_delay_s = 0.001
        cfg.backoff.max_delay_s = 0.002
        cfg.backoff.max_attempts = 2
        res = await buttermilk.collect(cfg)
        attempts = len(srv.requests)
    assert res.error_count == 1
    assert attempts == 2


async def test_in_place_header_edits_on_a_config_endpoint_reach_the_wire(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = _config(tmp_path, srv.base_url)
        cfg.endpoints[0].headers["X-Probe"] = "config-level"
        res = await buttermilk.collect(cfg)
        sent = srv.requests[0].headers
    assert res.ok_count == 1
    assert sent.get("x-probe") == "config-level"


async def test_in_place_header_edits_on_a_passed_endpoint_reach_the_wire(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        ep = LLMEndpoint(id="m", model="vendor/m", base_url=srv.base_url, params=PARAMS)
        ep.headers["X-Probe"] = "endpoint-level"
        res = await buttermilk.collect(records=[buttermilk.Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
        sent = srv.requests[0].headers
    assert res.ok_count == 1
    assert sent.get("x-probe") == "endpoint-level"


async def test_in_place_edits_to_a_chat_url_endpoint_take_effect(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        ep = LLMEndpoint(id="m", model="vendor/m", chat_url=f"{srv.base_url}/custom:predict", params=PARAMS)
        ep.headers["X-Probe"] = "chat-url"
        cfg = _config(tmp_path, srv.base_url)
        cfg.endpoints = [ep]
        cfg.reference_fields.append("gold")
        res = await buttermilk.collect(cfg)
        req = srv.requests[0]
    assert res.ok_count == 1
    assert req.path.endswith("/custom:predict")
    assert req.headers.get("x-probe") == "chat-url"
    assert GOLD not in req.body.decode("utf-8")


def test_yaml_loaded_chat_url_endpoint_still_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "buttermilk.yaml"
    path.write_text(
        "corpus: c.jsonl\nsink: o.jsonl\nparams: {temperature: 0, max_tokens: 8}\n"
        "endpoints:\n  - {id: m, model: vendor/m, chat_url: 'https://h.example/x:rawPredict'}\n",
        encoding="utf-8",
    )
    cfg = load_config(path, env={})
    again = resolve_config_env(cfg, env={})
    assert again.endpoints[0].chat_url == "https://h.example/x:rawPredict"
    assert "base_url" not in again.endpoints[0].model_fields_set
