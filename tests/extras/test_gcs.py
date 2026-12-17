# SPDX-License-Identifier: GPL-3.0-or-later
"""[gcs] extra against a local fake GCS server (fsouza/fake-gcs-server in Docker) via SinkConfig.endpoint_url."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
import uuid
from collections.abc import Iterator

import pytest

gcsfs = pytest.importorskip("gcsfs")

import buttermilk  # noqa: E402
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record, SinkConfig  # noqa: E402
from tests.commit_then_fail import check_retry_replaces_the_committed_part, fail_after_object_upload_once  # noqa: E402
from tests.test_sink_edges import _obs  # noqa: E402
from tests.wire_server import Reply, chat_completion, serve  # noqa: E402

pytestmark = [pytest.mark.extras, pytest.mark.anyio]
# Pinned by digest (multi-arch index of tag 1.52) so a re-pushed tag cannot change what CI runs.
IMAGE = "fsouza/fake-gcs-server:1.52@sha256:666f86b873120818b10a5e68d99401422fcf8b00c1f27fe89599c35236f48b4c"
# Never let these tests touch real Google Cloud: anonymous token, emulator-only bucket names.
ANON = {"token": "anon", "project": "bm-fake-project"}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def gcs_endpoint() -> Iterator[str]:
    url = os.environ.get("BM_FAKE_GCS_URL")
    container = None
    if url is None:
        if shutil.which("docker") is None:
            pytest.skip("needs docker (or BM_FAKE_GCS_URL pointing at a running fake-gcs-server)")
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        container = f"bm-fake-gcs-{uuid.uuid4().hex[:8]}"
        subprocess.run(
            ["docker", "run", "-d", "--rm", "--name", container, "-p", f"127.0.0.1:{port}:4443", IMAGE, "-scheme", "http", "-external-url", url],
            check=True,
            capture_output=True,
        )
    deadline = time.monotonic() + 60
    while True:
        try:
            urllib.request.urlopen(f"{url}/storage/v1/b?project=x", timeout=1)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.3)
    req = urllib.request.Request(
        f"{url}/storage/v1/b?project=x", data=json.dumps({"name": "bm-test"}).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        urllib.request.urlopen(req, timeout=5)
    except urllib.error.HTTPError as exc:
        if exc.code != 409:
            raise
    yield url
    if container:
        subprocess.run(["docker", "rm", "-f", container], check=False, capture_output=True)


def _ep(base_url: str) -> LLMEndpoint:
    return LLMEndpoint(
        id="model_alias",
        model="vendor/model_alias",
        base_url=base_url,
        params=GenerationParams(temperature=0.0, max_tokens=8),
        backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1),
    )


RECORDS = [Record(record_id=f"r{i}", content=f"text {i}") for i in range(5)]


def test_endpoint_url_routes_gcs_sink_to_the_given_server(gcs_endpoint: str) -> None:
    sink = buttermilk.ObservationSink(SinkConfig(uri="gs://bm-test/route/obs.jsonl", endpoint_url=gcs_endpoint, storage_options=ANON))
    fs, _, _, _ = sink._fs_and_layout()
    assert fs._endpoint == gcs_endpoint


@pytest.mark.parametrize("uri", ["gs://bm-test/stem/obs.jsonl.gz", "gs://bm-test/dir/"], ids=["stem-gz", "directory"])
async def test_gcs_sink_round_trip_backfill_and_no_overwrite(gcs_endpoint: str, uri: str) -> None:
    sink = SinkConfig(uri=uri, endpoint_url=gcs_endpoint, storage_options=ANON)
    raw = gcsfs.GCSFileSystem(endpoint_url=gcs_endpoint, use_listings_cache=False, **ANON)
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res1 = await buttermilk.collect(records=RECORDS[:3], endpoints=[_ep(srv.base_url)], sink=sink)
        assert len(res1.read_observations()) == 3
        first = {p: raw.cat_file(p) for p in res1.observation_uris}
        res2 = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url)], sink=sink)
        assert len(srv.requests) == 5
    assert res2.skipped_backfill == 3
    assert {p: raw.cat_file(p) for p in first} == first
    assert sorted(o.record_id for o in res2.read_observations(all_existing=True)) == [r.record_id for r in RECORDS]


@pytest.mark.parametrize("uri", ["gs://bm-test/retry-stem/obs.jsonl.gz", "gs://bm-test/retry-dir/"], ids=["stem-gz", "directory"])
async def test_retry_after_a_committed_but_failed_upload_replaces_the_object(gcs_endpoint: str, uri: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fail_after_object_upload_once(monkeypatch, gcsfs.GCSFileSystem)
    sink = buttermilk.ObservationSink(SinkConfig(uri=uri, endpoint_url=gcs_endpoint, storage_options=ANON))
    await check_retry_replaces_the_committed_part(sink, _obs)
