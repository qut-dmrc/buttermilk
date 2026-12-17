# SPDX-License-Identifier: GPL-3.0-or-later
"""Sink layout edge cases: sibling sinks, temp files, endpoint_url routing, manifests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from buttermilk import Observation, ObservationRecordRef, ObservationSink, SinkConfig


def _obs(record_id: str, run_id: str) -> Observation:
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
        raw_response={"x": 1},
        latency_ms=1,
        observed_at=datetime.now(tz=UTC),
    )


def test_stem_sink_does_not_read_a_sibling_sinks_parts(tmp_path: Path) -> None:
    study = ObservationSink(tmp_path / "study.jsonl")
    sibling = ObservationSink(tmp_path / "study.v2.jsonl")
    study._write_observations_sync([_obs("mine", "run1")], run_id="run1", shard_index=0)
    sibling._write_observations_sync([_obs("theirs", "run2")], run_id="run2", shard_index=0)
    assert [o.record_id for o in study.read_observations_sync()] == ["mine"]
    assert [o.record_id for o in sibling.read_observations_sync()] == ["theirs"]


def test_leftover_temp_files_from_a_killed_write_are_ignored(tmp_path: Path) -> None:
    sink = ObservationSink(tmp_path / "obs.jsonl")
    sink._write_observations_sync([_obs("a", "run1")], run_id="run1", shard_index=0)
    (tmp_path / ".buttermilk-tmp-deadbeef").write_text('{"truncated": ', encoding="utf-8")
    assert [o.record_id for o in sink.read_observations_sync()] == ["a"]


@pytest.mark.parametrize("run_id", ["a.b", "a/b", "x=y"])
def test_run_ids_that_would_break_part_naming_are_rejected(tmp_path: Path, run_id: str) -> None:
    with pytest.raises(ValueError, match="run_id"):
        ObservationSink(tmp_path / "obs.jsonl")._write_observations_sync([_obs("a", "r")], run_id=run_id, shard_index=0)


def test_endpoint_url_on_unsupported_protocol_fails_loudly() -> None:
    with pytest.raises(ValueError, match="endpoint_url"):
        ObservationSink(SinkConfig(uri="memory://x/obs.jsonl", endpoint_url="http://127.0.0.1:1"))._fs_and_layout()
