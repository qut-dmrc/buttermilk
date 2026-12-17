# SPDX-License-Identifier: GPL-3.0-or-later
"""What identifies an endpoint for backfill: base_url form, query strings, and header values."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio
RECORDS = [Record(record_id=f"r{i}", content="x") for i in range(2)]


def _ep(base_url: str, **kwargs: object) -> LLMEndpoint:
    return LLMEndpoint(
        id="m",
        model="vendor/m",
        base_url=base_url,
        params=GenerationParams(temperature=0.0, max_tokens=8),
        backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1),
        **kwargs,  # type: ignore[arg-type]
    )


async def test_trailing_slash_on_base_url_is_the_same_endpoint(tmp_path: Path) -> None:
    sink = tmp_path / "o.jsonl"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        first = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url + "/v1")], sink=sink)
        again = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url + "/v1/")], sink=sink)
        assert {r.path for r in srv.requests} == {"/v1/chat/completions"}
    assert again.skipped_backfill == 2
    assert again.manifest.endpoints["m"].base_url == first.manifest.endpoints["m"].base_url == srv.base_url + "/v1"


async def test_base_url_with_query_string_keeps_the_query_after_the_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GW_KEY", "SECRET-QUERY-KEY")
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res = await buttermilk.collect(
            records=RECORDS[:1], endpoints=[_ep(srv.base_url + "/v1/?api-version=2024-10-21&key=${GW_KEY}")], sink=tmp_path / "o.jsonl"
        )
        assert srv.requests[0].path == "/v1/chat/completions?api-version=2024-10-21&key=SECRET-QUERY-KEY"
    assert res.ok_count == 1
    assert res.manifest.endpoints["m"].base_url == srv.base_url + "/v1?api-version=2024-10-21&key=${GW_KEY}"


@pytest.mark.parametrize("url", ["http://127.0.0.1:9/v1#frag", "127.0.0.1:9/v1", "ftp://127.0.0.1/v1", "http:///v1"])
async def test_unusable_base_url_fails_at_setup(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match="base_url"):
        await buttermilk.collect(records=RECORDS, endpoints=[_ep(url)], sink=tmp_path / "o.jsonl", dry_run=True)


async def test_changing_a_header_value_changes_the_endpoint_identity(tmp_path: Path) -> None:
    sink = tmp_path / "o.jsonl"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        a = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url, headers={"X-Route": "eu"})], sink=sink)
        with pytest.raises(ValueError, match="changed"):
            await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url, headers={"X-Route": "us"})], sink=sink, dry_run=True)
        b = await buttermilk.collect(
            records=RECORDS, endpoints=[_ep(srv.base_url, headers={"X-Route": "us"})], sink=sink, dry_run=True, backfill=False
        )
    assert a.manifest.endpoints["m"].config_hash != b.manifest.endpoints["m"].config_hash


async def test_http_endpoint_header_values_are_part_of_its_identity(tmp_path: Path) -> None:
    async def fn(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
        return {"route": client.headers["X-Route"]}

    a = await buttermilk.collect(records=RECORDS, endpoints=[buttermilk.http_endpoint(fn, headers={"X-Route": "eu"})], sink=tmp_path / "o.jsonl")
    b = await buttermilk.collect(
        records=RECORDS, endpoints=[buttermilk.http_endpoint(fn, headers={"X-Route": "us"})], sink=tmp_path / "o.jsonl", dry_run=True, backfill=False
    )
    assert a.manifest.endpoints["fn"].config_hash != b.manifest.endpoints["fn"].config_hash
