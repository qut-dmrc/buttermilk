# SPDX-License-Identifier: GPL-3.0-or-later
"""A row that cannot be written as JSON is recorded as an error row, not retried as a storage outage; a sink reads
exactly the files it writes, whatever characters its path holds; storage options can hold any JSON value."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from buttermilk import Observation, ObservationRecordRef, ObservationSink, SinkConfig
from buttermilk.runner import _StreamingObservationWriter
from buttermilk.schemas import ExecutionEnvMetadata, ResolvedEndpoint, RunManifest

pytestmark = pytest.mark.anyio


def _obs(record_id: str, raw: Any = None, run_id: str = "run1") -> Observation:
    return Observation(
        observation_id=f"o-{record_id}",
        run_id=run_id,
        manifest_id="m",
        record_id=record_id,
        record_hash="h",
        record_hashes=[ObservationRecordRef(record_id=record_id, record_hash="h")],
        endpoint_id="e",
        endpoint_kind="rest",
        model_alias="e",
        provider_model_id="e",
        repeat_idx=0,
        attempt=1,
        status="ok",
        raw_response={"x": 1} if raw is None else raw,
        latency_ms=1,
        observed_at=datetime.now(tz=UTC),
    )


class _Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def _writer(sink: ObservationSink) -> _StreamingObservationWriter:
    return _StreamingObservationWriter(sink, run_id="run1", shard_index=0, max_buffer=1000, max_age_s=2.0, clock=_Clock())


class _Custom:
    def __repr__(self) -> str:
        return "<Custom thing>"


@pytest.mark.parametrize(
    ("raw", "kept"),
    [
        ({"v": _Custom()}, "<Custom thing>"),
        ({"v": b"\xff"}, "xff"),
        ({"text": "broken \ud83d escape"}, "ud83d"),
    ],
    ids=["custom-object", "invalid-bytes", "lone-surrogate"],
)
async def test_a_row_that_cannot_be_serialised_is_recorded_as_an_error_and_the_rest_are_written(
    tmp_path: Path, raw: dict[str, Any], kept: str
) -> None:
    sink = ObservationSink(tmp_path / "out")
    writer = _writer(sink)
    for obs in (_obs("a"), _obs("bad", raw), _obs("c")):
        await writer.add(obs)
    await writer.flush()  # must not raise or leave anything waiting
    assert writer._unwritten == []
    assert writer._failing_since is None
    rows = {o.record_id: o for o in sink.read_observations_sync()}
    assert sorted(rows) == ["a", "bad", "c"]
    assert rows["a"].status == rows["c"].status == "ok"
    bad = rows["bad"]
    assert bad.status == "error"
    assert not bad.is_done  # a resume asks again
    assert bad.error_type == "unserialisable_observation"
    assert bad.error_message
    assert isinstance(bad.raw_response, str)
    assert kept in bad.raw_response  # what the platform sent is kept as faithfully as it can be written
    assert writer.error_count == 1
    assert writer.ok_count == 2


async def test_serialisation_failure_does_not_wait_for_the_outage_limit(tmp_path: Path) -> None:
    sink = ObservationSink(tmp_path / "obs.jsonl")
    writer = _writer(sink)
    await writer.add(_obs("bad", {"v": _Custom()}))
    await writer.flush(final=True)
    assert [o.record_id for o in sink.read_observations_sync()] == ["bad"]


def _write(sink: ObservationSink, rid: str) -> None:
    sink._write_observations_sync([_obs(rid)], run_id="run1", shard_index=0)


def test_a_directory_sink_ignores_other_jsonl_files_next_to_it(tmp_path: Path) -> None:
    (tmp_path / "corpus.jsonl").write_text('{"record_id": "r1", "content": "hello"}\n')
    sink = ObservationSink(tmp_path)
    _write(sink, "a")
    assert [o.record_id for o in sink.read_observations_sync()] == ["a"]
    assert [o.record_id for o in ObservationSink(tmp_path).read_observations_sync()] == ["a"]
    assert sink.existing_keys_sync()


_ODD = ["Study [pilot]", "what? *star*", "{a,b}", "back\\slash", "plain"]


@pytest.mark.parametrize("name", _ODD)
@pytest.mark.parametrize("layout", ["dir", "obs.jsonl", "obs.jsonl.gz"])
def test_reads_find_what_writes_made_in_paths_with_glob_characters_locally(tmp_path: Path, name: str, layout: str) -> None:
    uri = str(tmp_path / name / (layout if layout != "dir" else "out"))
    sink = ObservationSink(uri)
    _write(sink, "a")
    sink._write_observations_sync([_obs("b")], run_id="run1", shard_index=1)
    assert sorted(o.record_id for o in sink.read_observations_sync()) == ["a", "b"]


@pytest.mark.parametrize("name", _ODD)
def test_manifests_are_found_in_paths_with_glob_characters(tmp_path: Path, name: str) -> None:
    sink = ObservationSink(str(tmp_path / name / "out"))
    manifest = _manifest()
    sink._write_manifest_sync(manifest)
    assert list(sink.read_manifests_sync()) == [manifest.manifest_id]


@pytest.mark.parametrize("name", _ODD)
@pytest.mark.parametrize("layout", ["dir", "obs.jsonl.gz"])
def test_reads_find_what_writes_made_in_paths_with_glob_characters_in_memory(name: str, layout: str) -> None:
    base = f"memory://{uuid.uuid4().hex}/{name}"
    uri = base + ("/out" if layout == "dir" else f"/{layout}")
    sink = ObservationSink(uri)
    _write(sink, "a")  # the uuid keeps this run's files apart from any other test's in the shared memory filesystem
    sink._write_manifest_sync(_manifest())
    assert [o.record_id for o in sink.read_observations_sync()] == ["a"]
    assert len(sink.read_manifests_sync()) == 1


def _manifest() -> RunManifest:
    return RunManifest(
        manifest_id="man_1",
        run_id="run1",
        created_at=datetime.now(tz=UTC),
        buttermilk_version="2.0.0",
        study_git_sha="abc",
        uv_lock_hash="def",
        endpoints={"ep1": ResolvedEndpoint(endpoint_kind="cots", adapter="http_endpoint", base_url=None, model_or_path="ep1", config_hash="0" * 64)},
        execution_env=ExecutionEnvMetadata(
            runner_type="local", concurrency=1, backoff={"initial_delay_s": 1.0, "max_attempts": 2}, python_version="3.11.2", os_platform="Linux"
        ),
    )


def test_storage_options_take_any_json_value() -> None:
    opts = {
        "anon": True,
        "requester_pays": True,
        "client_kwargs": {"region_name": "ap-southeast-2"},
        "config_kwargs": {"retries": {"max_attempts": 3}},
    }
    cfg = SinkConfig(uri="s3://bucket/x", storage_options=opts, endpoint_url="http://localhost:9000")
    resolved = ObservationSink(cfg)._storage_options()
    assert resolved["anon"] is True
    assert resolved["client_kwargs"] == {"region_name": "ap-southeast-2", "endpoint_url": "http://localhost:9000"}
    assert resolved["config_kwargs"] == {"retries": {"max_attempts": 3}}
