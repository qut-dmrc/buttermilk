# SPDX-License-Identifier: GPL-3.0-or-later
"""A run can last a week: part names never repeat, nothing is overwritten or duplicated, storage outages are ridden out,
and the plan, the sink and a resume do not grow memory per cell or per part."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import pytest
from fsspec.implementations.local import LocalFileSystem

import buttermilk
from buttermilk import GenerationParams, LLMEndpoint, Observation, ObservationRecordRef, ObservationSink, Record
from buttermilk.runner import FLUSH_MAX_OBSERVATIONS, SINK_OUTAGE_LIMIT_S, _StreamingObservationWriter
from tests.wire_server import Reply, WireRequest, chat_completion, serve

pytestmark = pytest.mark.anyio
_POSIX_NON_ROOT = pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permission bits; root bypasses them")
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


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _writer(sink: ObservationSink, clock: _Clock | None = None) -> _StreamingObservationWriter:
    kwargs: dict[str, Any] = {"clock": clock} if clock is not None else {}
    return _StreamingObservationWriter(sink, run_id="run1", shard_index=0, max_buffer=1000, max_age_s=2.0, **kwargs)


def _endpoint(base_url: str, **kwargs: Any) -> LLMEndpoint:
    return LLMEndpoint(id="m", model="vendor/m", base_url=base_url, params=GenerationParams(temperature=0.0, max_tokens=8), **kwargs)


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
    await writer.flush()  # the write landed but reported failure: kept for a retry, not raised
    await writer.add(_obs("c"))
    await writer.flush()  # the failed batch is retried first, under its own name
    assert _rows(sink) == ["a", "b", "c"]  # no duplicates
    assert writer.written == 3
    assert len(list(tmp_path.glob("obs.*.part-*.jsonl"))) == 2


def test_a_directory_named_like_a_part_is_not_read(tmp_path: Path) -> None:
    sink = ObservationSink(tmp_path / "obs.jsonl")
    sink._write_observations_sync([_obs("a")], run_id="run1", shard_index=0, part_index=0)
    (tmp_path / "obs.run2.part-0000-00000000.jsonl").mkdir()
    assert _rows(sink) == ["a"]


async def test_cells_run_in_plan_order_on_a_fixed_number_of_workers(tmp_path: Path) -> None:
    lock = threading.Lock()
    in_flight, most, order = 0, 0, []

    def responder(req: WireRequest) -> Reply:
        nonlocal in_flight, most
        with lock:
            in_flight += 1
            most = max(most, in_flight)
            order.append(req.json()["messages"][-1]["content"])
        time.sleep(0.05)
        with lock:
            in_flight -= 1
        return Reply.json(chat_completion("fine"))

    records = [Record(record_id=f"r{i:02d}", content=f"text {i:02d}") for i in range(12)]
    with serve(responder) as srv:
        res = await buttermilk.collect(records=records, endpoints=[_endpoint(srv.base_url, concurrency=3)], sink=tmp_path / "a.jsonl")
        assert (res.ok_count, most) == (12, 3)
        order.clear()
        await buttermilk.collect(records=records, endpoints=[_endpoint(srv.base_url, concurrency=1)], sink=tmp_path / "b.jsonl")
    assert order == [f"text {i:02d}" for i in range(12)]


@_POSIX_NON_ROOT
async def test_a_brief_storage_failure_keeps_the_rows_and_the_run_going(tmp_path: Path) -> None:
    sink_dir = tmp_path / "out"
    sink_dir.mkdir()
    sink = ObservationSink(sink_dir / "obs.jsonl")
    clock = _Clock()
    writer = _writer(sink, clock)
    await writer.add(_obs("a"))
    sink_dir.chmod(0o555)
    try:
        await writer.flush()  # fails, is logged, does not raise
        await writer.add(_obs("b"))
        clock.now += SINK_OUTAGE_LIMIT_S - 1
        await writer.flush()  # still failing, still within the limit
    finally:
        sink_dir.chmod(0o755)
    await writer.add(_obs("c"))
    await writer.flush()
    assert _rows(sink) == ["a", "b", "c"]
    assert writer.written == 3


@_POSIX_NON_ROOT
async def test_a_long_storage_outage_stops_the_run_and_keeps_the_rows_for_a_last_try(tmp_path: Path) -> None:
    sink_dir = tmp_path / "out"
    sink_dir.mkdir()
    clock = _Clock()
    writer = _writer(ObservationSink(sink_dir / "obs.jsonl"), clock)
    await writer.add(_obs("a"))
    sink_dir.chmod(0o555)
    try:
        await writer.flush()
        clock.now += SINK_OUTAGE_LIMIT_S
        with pytest.raises(PermissionError):
            await writer.flush()
    finally:
        sink_dir.chmod(0o755)
    await writer.flush(final=True)
    assert _rows(ObservationSink(sink_dir / "obs.jsonl")) == ["a"]


@_POSIX_NON_ROOT
async def test_new_calls_pause_while_storage_is_down_and_resume_when_it_is_back(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    (out / "manifests").mkdir(parents=True)
    calls = 0

    def responder(_: WireRequest) -> Reply:
        nonlocal calls
        calls += 1
        return Reply.json(chat_completion("fine"), delay_s=0.01)

    n, concurrency = FLUSH_MAX_OBSERVATIONS + 40, 4
    records = [Record(record_id=f"r{i:04d}", content=f"text {i}") for i in range(n)]
    seen_at_pause = 0

    async def restore_storage_once_calls_stop() -> None:
        nonlocal seen_at_pause
        last, still = -1, 0.0
        while still < 3.0:  # calls have stopped for 3 s
            await anyio.sleep(0.25)
            still, last = (still + 0.25, last) if calls == last else (0.0, calls)
        seen_at_pause = calls
        out.chmod(0o755)

    out.chmod(0o555)  # manifests/ stays writable; observation parts cannot be created
    try:
        with serve(responder) as srv:
            async with anyio.create_task_group() as tg:
                tg.start_soon(restore_storage_once_calls_stop)
                res = await buttermilk.collect(records=records, endpoints=[_endpoint(srv.base_url, concurrency=concurrency)], sink=out / "obs.jsonl")
    finally:
        out.chmod(0o755)
    assert seen_at_pause <= FLUSH_MAX_OBSERVATIONS + concurrency  # paused with at most max_buffer rows (plus calls in flight) held
    assert (res.ok_count, res.observations_written, calls) == (n, n, n)
    assert len(_rows(ObservationSink(out / "obs.jsonl"))) == n
    assert "sink_write_failed_retrying" in capfd.readouterr().err


async def test_a_run_where_every_call_failed_does_not_block_a_changed_config(tmp_path: Path) -> None:
    records = [Record(record_id="a", content="x")]
    with serve(lambda _: Reply.json({"error": "down"}, status=400)) as down:
        await buttermilk.collect(records=records, endpoints=[_endpoint(down.base_url)], sink=tmp_path / "o.jsonl")
    with serve(lambda _: Reply.json(chat_completion("fine"))) as up:
        res = await buttermilk.collect(records=records, endpoints=[_endpoint(up.base_url)], sink=tmp_path / "o.jsonl")
    assert (res.ok_count, res.skipped_backfill) == (1, 0)
