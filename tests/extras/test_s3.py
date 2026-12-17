# SPDX-License-Identifier: GPL-3.0-or-later
"""[s3] extra against a real local S3 API (moto server) via endpoint_url: writes, reads, backfill, and 'append' semantics."""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Iterator
from typing import Any

import anyio
import pytest

pytest.importorskip("s3fs")
moto_server = pytest.importorskip("moto.server")
boto3 = pytest.importorskip("boto3")

import s3fs  # noqa: E402

import buttermilk  # noqa: E402
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record, SinkConfig  # noqa: E402
from tests.commit_then_fail import check_retry_replaces_the_committed_part, fail_after_object_upload_once  # noqa: E402
from tests.test_sink_edges import _obs  # noqa: E402
from tests.wire_server import Reply, chat_completion, serve  # noqa: E402

pytestmark = [pytest.mark.extras, pytest.mark.anyio]
CREDS = {"key": "testing-access-key", "secret": "testing-secret-key"}


@pytest.fixture(scope="module")
def s3_endpoint() -> Iterator[str]:
    # Isolate from any real AWS configuration on the machine; everything goes to the local stand-in.
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("AWS_")}
    os.environ["AWS_DEFAULT_REGION"] = "us-east-1"
    os.environ["AWS_CONFIG_FILE"] = os.devnull
    os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    host, port = server.get_host_and_port()
    url = f"http://{host}:{port}"
    boto3.client("s3", endpoint_url=url, aws_access_key_id=CREDS["key"], aws_secret_access_key=CREDS["secret"]).create_bucket(Bucket="bm-test")
    yield url
    server.stop()
    for key in [k for k in os.environ if k.startswith("AWS_")]:
        del os.environ[key]
    os.environ.update(saved)


def _sink(endpoint_url: str, uri: str) -> SinkConfig:
    return SinkConfig(uri=uri, endpoint_url=endpoint_url, storage_options=CREDS)


def _raw_fs(endpoint_url: str) -> Any:
    return s3fs.S3FileSystem(client_kwargs={"endpoint_url": endpoint_url}, use_listings_cache=False, **CREDS)


def _ep(base_url: str) -> LLMEndpoint:
    return LLMEndpoint(
        id="model_alias",
        model="vendor/model_alias",
        base_url=base_url,
        params=GenerationParams(temperature=0.0, max_tokens=8),
        backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1),
    )


RECORDS = [Record(record_id=f"r{i}", content=f"text {i}") for i in range(6)]


@pytest.mark.parametrize("uri", ["s3://bm-test/stem/obs.jsonl.gz", "s3://bm-test/dir/"], ids=["stem-gz", "directory"])
async def test_s3_sink_round_trip_backfill_and_no_overwrite(s3_endpoint: str, uri: str) -> None:
    raw = _raw_fs(s3_endpoint)
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res1 = await buttermilk.collect(records=RECORDS[:4], endpoints=[_ep(srv.base_url)], sink=_sink(s3_endpoint, uri))
        assert res1.ok_count == 4
        # Same-process read-back right after the write must see the new objects (no stale listing cache).
        assert len(res1.read_observations()) == 4
        first_parts = {p: raw.cat_file(p) for p in res1.observation_uris}
        assert all(p.startswith("bm-test/") for p in first_parts)

        res2 = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url)], sink=_sink(s3_endpoint, uri))
        assert res2.skipped_backfill == 4
        assert res2.ok_count == 2
        assert len(srv.requests) == 6
    # 'Append' on an object store = a new immutable object per flush; the first run's objects are byte-identical.
    assert set(first_parts).isdisjoint(res2.observation_uris)
    assert {p: raw.cat_file(p) for p in first_parts} == first_parts
    lines = []
    for path in [*first_parts, *res2.observation_uris]:
        data = raw.cat_file(path)
        lines += (gzip.decompress(data) if path.endswith(".gz") else data).decode("utf-8").splitlines()
    assert sorted(json.loads(line)["record_id"] for line in lines) == [f"r{i}" for i in range(6)]
    manifests = (
        raw.glob(uri.removeprefix("s3://").rstrip("/").rsplit("/", 1)[0] + "/manifests/*.json")
        if uri.endswith(".gz")
        else raw.glob(uri.removeprefix("s3://") + "manifests/*.json")
    )
    assert len(manifests) == 2
    assert len(res2.read_observations(all_existing=True)) == 6


async def test_concurrent_shards_writing_same_prefix_never_clobber(s3_endpoint: str) -> None:
    uri = "s3://bm-test/shards/obs.jsonl"
    records = [Record(record_id=f"s{i}", content=f"t{i}") for i in range(20)]
    with serve(lambda _: Reply.json(chat_completion("ok"), delay_s=0.01)) as srv:
        results: list[buttermilk.CollectResult] = []

        async def shard(idx: int) -> None:
            results.append(
                await buttermilk.collect(records=records, endpoints=[_ep(srv.base_url)], sink=_sink(s3_endpoint, uri), shard_index=idx, shard_count=4)
            )

        async with anyio.create_task_group() as tg:
            for idx in range(4):
                tg.start_soon(shard, idx)
    assert sum(r.ok_count for r in results) == 20
    stored = buttermilk.ObservationSink(_sink(s3_endpoint, uri)).read_observations_sync()
    assert sorted(o.record_id for o in stored) == sorted(r.record_id for r in records)


def test_endpoint_url_is_required_to_reach_the_stand_in(s3_endpoint: str) -> None:
    """Without endpoint_url, s3fs would talk to real AWS; the sink must route through endpoint_url when set."""
    sink = buttermilk.ObservationSink(_sink(s3_endpoint, "s3://bm-test/route/obs.jsonl"))
    fs, _, _, _ = sink._fs_and_layout()
    assert fs.client_kwargs["endpoint_url"] == s3_endpoint


@pytest.mark.parametrize("uri", ["s3://bm-test/retry-stem/obs.jsonl.gz", "s3://bm-test/retry-dir/"], ids=["stem-gz", "directory"])
async def test_retry_after_a_committed_but_failed_upload_replaces_the_object(s3_endpoint: str, uri: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fail_after_object_upload_once(monkeypatch, s3fs.S3FileSystem)
    await check_retry_replaces_the_committed_part(buttermilk.ObservationSink(_sink(s3_endpoint, uri)), _obs)
