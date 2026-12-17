# SPDX-License-Identifier: GPL-3.0-or-later
"""Endpoint `auth`: explicit, applied to every try under the retry layer, recorded by method only, outside config_hash.

The Google login itself is tested against a local token server in tests/extras/test_google.py ([google] extra).
"""

from __future__ import annotations

import sys
from collections.abc import AsyncGenerator
from pathlib import Path

import httpx
import pytest
import yaml

import buttermilk
import buttermilk.wrapper
from buttermilk import BackoffConfig, CollectConfig, GenerationParams, LLMEndpoint, Record
from buttermilk.auth import GoogleAuth
from tests.wire_server import Reply, WireRequest, chat_completion, serve

pytestmark = pytest.mark.anyio

PARAMS = GenerationParams(temperature=0.0, max_tokens=8)


class CountingAuth(httpx.Auth):
    """A token that changes on every use, as a renewing login's may."""

    def __init__(self) -> None:
        self.used = 0

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        self.used += 1
        request.headers["Authorization"] = f"Bearer t{self.used}"
        yield request


def _bearer(request: WireRequest) -> str | None:
    return next((value for key, value in request.headers.items() if key.lower() == "authorization"), None)


async def test_a_python_auth_object_is_applied_to_every_try(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(buttermilk.wrapper, "_sleep", no_wait)
    replies = [Reply.json({"error": {"message": "quota"}}, status=429, headers={"Retry-After": "3600"}), Reply.json(chat_completion("fine"))]
    auth = CountingAuth()
    with serve(lambda _: replies.pop(0)) as srv:
        ep = LLMEndpoint(id="m", model="vendor/m", base_url=srv.base_url, auth=auth, params=PARAMS)
        result = await buttermilk.collect(records=[Record(record_id="r1", content="hi")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    assert [_bearer(r) for r in srv.requests] == ["Bearer t1", "Bearer t2"]
    assert result.manifest.endpoints["m"].operational_policy["auth"] == "custom:CountingAuth"
    assert "Bearer t" not in result.manifest.model_dump_json()


async def test_switching_from_a_key_to_a_login_keeps_the_config_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BM_TOKEN", "not-a-real-token")
    with_key = LLMEndpoint(id="m", model="vendor/m", base_url="http://127.0.0.1:9/v1", api_key="${BM_TOKEN}", params=PARAMS)
    with_login = with_key.model_copy(update={"api_key": None, "auth": CountingAuth()})
    hashes = []
    for ep in (with_key, with_login):
        result = await buttermilk.collect(records=[Record(record_id="r1", content="hi")], endpoints=[ep], sink=tmp_path / "o.jsonl", dry_run=True)
        hashes.append(result.manifest.endpoints["m"].config_hash)
    assert hashes[0] == hashes[1]


@pytest.mark.parametrize("clash", [{"api_key": "${BM_TOKEN}"}, {"headers": {"authorization": "Bearer ${BM_TOKEN}"}}])
def test_auth_and_another_authorization_are_refused(clash: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="auth supplies the Authorization header"):
        LLMEndpoint(id="m", model="vendor/m", auth="google", params=PARAMS, **clash)  # type: ignore[arg-type]


def test_auth_google_is_written_in_yaml_and_nothing_else_is_accepted() -> None:
    raw = yaml.safe_load("""
corpus: records.jsonl
sink: out.jsonl
endpoints:
  - id: gemini
    model: google/gemini-x
    chat_url: https://example.invalid/v1/chat/completions
    auth: google
    params: {temperature: 0.0, max_tokens: 8}
""")
    (ep,) = CollectConfig.model_validate(raw).endpoints
    assert isinstance(ep, LLMEndpoint)
    assert ep.auth == "google"
    raw["endpoints"][0]["auth"] = "gcloud"
    with pytest.raises(ValueError, match="auth"):
        CollectConfig.model_validate(raw)


async def test_without_the_google_extra_auth_google_fails_at_setup_in_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "google.auth.transport.requests", None)  # as if `requests` were not installed
    ep = LLMEndpoint(id="m", model="vendor/m", base_url="http://127.0.0.1:9/v1", auth="google", params=PARAMS, backoff=BackoffConfig())
    with pytest.raises(ImportError, match=r"buttermilk\[google\]"):
        await buttermilk.collect(records=[Record(record_id="r1", content="hi")], endpoints=[ep], sink=tmp_path / "o.jsonl", dry_run=True)


def test_http_endpoint_accepts_auth_google() -> None:
    async def fn(record: Record, client: httpx.AsyncClient) -> str:
        return "x"

    assert isinstance(buttermilk.http_endpoint(fn, auth="google").auth, GoogleAuth)
