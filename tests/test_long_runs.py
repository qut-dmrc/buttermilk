# SPDX-License-Identifier: GPL-3.0-or-later
"""A run can last a week: part names never repeat within a run, a part is never overwritten, and a retried write is not duplicated."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fsspec.implementations.local import LocalFileSystem

from buttermilk import Observation, ObservationRecordRef, ObservationSink
from buttermilk.runner import _StreamingObservationWriter

pytestmark = pytest.mark.anyio
# How releases before per-run part numbers recognised a stem sink's own parts.
_OLD_READER_PART = re.compile(r"^obs(\.[^./]+\.part-\d{4}-[0-9a-f]{8})?\.jsonl(\.gz)?$")


def _obs(record_id: str) -> Observation:
    return Observation(
        observation_id=f"o-{record_id}",
        run_id="run1",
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


def _writer(sink: ObservationSink) -> _StreamingObservationWriter:
    return _StreamingObservationWriter(sink, run_id="run1", shard_index=0, max_buffer=1000, max_age_s=2.0)


def _rows(sink: ObservationSink) -> list[str]:
    return sorted(o.record_id for o in sink.read_observations_sync())


@pytest.mark.parametrize("layout", ["obs.jsonl", "obs.jsonl.gz", "out"])
async def test_part_names_count_up_within_a_run_and_older_readers_still_match_them(tmp_path: Path, layout: str) -> None:
    sink = ObservationSink(tmp_path / layout)
    writer = _writer(sink)
    for rid in ("a", "b", "c"):
        await writer.add(_obs(rid))
        await writer.flush()
    names = [Path(uri).name for uri in writer.uris]
    assert [re.search(r"part-0000-([0-9a-f]+)\.", n).group(1) for n in names] == ["00000000", "00000001", "00000002"]  # type: ignore[union-attr]
    if layout != "out":
        assert all(_OLD_READER_PART.match(n) for n in names)
    assert _rows(sink) == ["a", "b", "c"]


async def test_a_part_is_never_overwritten_with_different_rows(tmp_path: Path) -> None:
    sink = ObservationSink(tmp_path / "obs.jsonl")
    row = _obs("a")
    path = sink._write_observations_sync([row], run_id="run1", shard_index=0, part_index=7)
    before = Path(path).read_bytes()
    with pytest.raises(FileExistsError, match="part-0000-00000007"):
        sink._write_observations_sync([_obs("b")], run_id="run1", shard_index=0, part_index=7)
    assert Path(path).read_bytes() == before
    # Writing the same rows to the same name again is a no-op, which is what makes a retried write safe.
    assert sink._write_observations_sync([row], run_id="run1", shard_index=0, part_index=7) == path
    assert _rows(sink) == ["a"]


async def test_a_write_that_lands_but_reports_failure_is_retried_to_the_same_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sink = ObservationSink(tmp_path / "obs.jsonl")
    real_mv = LocalFileSystem.mv
    failures = iter([True])

    def mv_then_fail(self: LocalFileSystem, path1: str, path2: str, **kwargs: Any) -> None:
        real_mv(self, path1, path2, **kwargs)
        if next(failures, False):
            msg = "connection reset after the file was committed"
            raise OSError(msg)

    monkeypatch.setattr(LocalFileSystem, "mv", mv_then_fail)
    writer = _writer(sink)
    await writer.add(_obs("a"))
    await writer.add(_obs("b"))
    with pytest.raises(OSError, match="connection reset"):
        await writer.flush()
    await writer.add(_obs("c"))
    await writer.flush()  # as at the end of a run: the failed batch is retried first, under its own name
    assert _rows(sink) == ["a", "b", "c"]  # no duplicates
    assert writer.written == 3
    assert len(list(tmp_path.glob("obs.*.part-*.jsonl"))) == 2
