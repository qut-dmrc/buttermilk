# SPDX-License-Identifier: GPL-3.0-or-later
"""Extra params keys reach the request body as written; Gemini on Vertex is sent safety_settings OFF unless params set them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record
from buttermilk.adapters.openai import VERTEX_GEMINI_SAFETY_OFF
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio

# Plain http, so the request can go through the local server acting as a forward proxy: no call leaves the machine.
VERTEX_URL = "http://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi/chat/completions"
BLOCK_HIGH = [{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"}]


async def _sent(tmp_path: Path, *, model: str, vertex: bool, **params: Any) -> tuple[dict[str, Any], buttermilk.CollectResult]:
    """Run one cell and return the request body the server received, plus the result."""
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        url = {"chat_url": VERTEX_URL} if vertex else {"base_url": srv.base_url}
        ep = LLMEndpoint(
            id="m",
            model=model,
            params=GenerationParams.model_validate({"temperature": 0.0, "max_tokens": 8, **params}),
            backoff=BackoffConfig(initial_delay_s=0.01, max_delay_s=0.02, max_attempts=1),
            **url,
        )
        res = await buttermilk.collect(
            records=[Record(record_id="r1", content="Hello")],
            endpoints=[ep],
            sink=tmp_path / "obs.jsonl",
            transport=httpx.AsyncHTTPTransport(proxy=srv.base_url) if vertex else None,
        )
    assert res.ok_count == 1
    (req,) = srv.requests
    if vertex:
        assert req.path == VERTEX_URL  # proxied, as sent to the Vertex host
    return req.json(), res


async def test_gemini_on_vertex_is_sent_safety_settings_off_by_default_and_records_them(tmp_path: Path) -> None:
    body, res = await _sent(tmp_path, model="google/gemini-2.5-flash", vertex=True)
    assert body["extra_body"] == {"google": {"safety_settings": VERTEX_GEMINI_SAFETY_OFF}}
    assert "google" not in body
    assert "safety_settings" not in body
    assert res.manifest.endpoints["m"].explicit_generation_params["extra_body"] == body["extra_body"]
    assert res.manifest.endpoints["m"].content_filter == {"extra_body": body["extra_body"]}


@pytest.mark.parametrize(
    "params",
    [{"google": {"safety_settings": BLOCK_HIGH}}, {"extra_body": {"google": {"safety_settings": BLOCK_HIGH}}}],
    ids=["google", "extra_body.google"],
)
async def test_researcher_safety_settings_replace_the_default(tmp_path: Path, params: dict[str, Any]) -> None:
    body, res = await _sent(tmp_path, model="google/gemini-2.5-flash", vertex=True, **params)
    sent = {k: body[k] for k in params}
    assert sent == params
    assert ("extra_body" in body) == ("extra_body" in params)  # ours is not added beside theirs
    recorded = res.manifest.endpoints["m"].explicit_generation_params
    assert {k: recorded[k] for k in params} == params
    assert res.manifest.endpoints["m"].content_filter == "none"  # buttermilk added nothing; theirs is in params


async def test_other_google_options_are_kept_beside_the_default(tmp_path: Path) -> None:
    thinking = {"thinking_config": {"thinking_budget": 0}}
    body, _ = await _sent(tmp_path, model="google/gemini-2.5-flash", vertex=True, extra_body={"google": thinking})
    assert body["extra_body"]["google"] == {**thinking, "safety_settings": VERTEX_GEMINI_SAFETY_OFF}


async def test_non_gemini_model_on_vertex_gets_no_default(tmp_path: Path) -> None:
    body, res = await _sent(tmp_path, model="meta/llama-4-maverick", vertex=True)
    assert "extra_body" not in body
    assert "extra_body" not in res.manifest.endpoints["m"].explicit_generation_params


async def test_gemini_off_vertex_gets_no_default_and_extras_pass_through_as_written(tmp_path: Path) -> None:
    extra = {"plugins": [{"id": "web", "max_results": 1}], "verbosity": "low"}
    body, res = await _sent(tmp_path, model="google/gemini-2.5-flash", vertex=False, **extra)
    assert "extra_body" not in body
    assert {k: body[k] for k in extra} == extra
    assert res.manifest.endpoints["m"].explicit_generation_params == {"temperature": 0.0, "max_tokens": 8, **extra}


@pytest.mark.parametrize("key", ["model", "messages", "response_format", "stream"])
def test_keys_buttermilk_sets_itself_are_refused(key: str) -> None:
    with pytest.raises(ValidationError, match=key):
        GenerationParams.model_validate({"temperature": 0.0, "max_tokens": 8, key: True})


async def test_extras_change_config_hash_only_when_present(tmp_path: Path) -> None:
    async def config_hash(**params: Any) -> str:
        ep = LLMEndpoint(
            id="m",
            model="vendor/m",
            base_url="http://127.0.0.1:9",
            params=GenerationParams.model_validate({"temperature": 0.0, "max_tokens": 8, **params}),
        )
        res = await buttermilk.collect(records=[Record(record_id="r1", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl", dry_run=True)
        return res.manifest.endpoints["m"].config_hash

    assert await config_hash(verbosity="low") != await config_hash()


async def test_endpoint_with_no_filter_option_from_buttermilk_is_recorded_and_warned_in_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gemini_vertex = LLMEndpoint(id="g", model="google/gemini-2.5-flash", chat_url=VERTEX_URL, params=GenerationParams(temperature=0.0, max_tokens=8))
    other = LLMEndpoint(id="o", model="vendor/m", base_url="http://127.0.0.1:9", params=GenerationParams(temperature=0.0, max_tokens=8))
    res = await buttermilk.collect(
        records=[Record(record_id="r1", content="x")], endpoints=[gemini_vertex, other], sink=tmp_path / "o.jsonl", dry_run=True
    )
    assert res.manifest.endpoints["g"].content_filter == {"extra_body": {"google": {"safety_settings": VERTEX_GEMINI_SAFETY_OFF}}}
    assert res.manifest.endpoints["o"].content_filter == "none"
    warnings = [json.loads(line) for line in capsys.readouterr().err.splitlines() if "no_content_filter_option_set" in line]
    assert [w["endpoint"] for w in warnings] == ["o"]
    assert warnings[0]["level"] == "warning"
    assert "platform's own default applies" in warnings[0]["message"]


@pytest.mark.parametrize("params", [{"extra_body": "x"}, {"extra_body": {"google": ["x"]}}], ids=["extra_body", "extra_body.google"])
async def test_default_that_cannot_be_added_fails_at_setup(tmp_path: Path, params: dict[str, Any]) -> None:
    ep = LLMEndpoint(
        id="g",
        model="google/gemini-2.5-flash",
        chat_url=VERTEX_URL,
        params=GenerationParams.model_validate({"temperature": 0.0, "max_tokens": 8, **params}),
    )
    with pytest.raises(ValueError, match="Cannot add the default safety_settings"):
        await buttermilk.collect(records=[Record(record_id="r1", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl", dry_run=True)
