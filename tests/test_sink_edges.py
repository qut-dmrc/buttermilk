# SPDX-License-Identifier: GPL-3.0-or-later
"""Sink layout edge cases: sibling sinks, temp files, endpoint_url routing, manifests."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

import buttermilk
from buttermilk import GenerationParams, LLMEndpoint, Observation, ObservationRecordRef, ObservationSink, Record, SinkConfig
from buttermilk.runner import _StreamingObservationWriter
from tests.commit_then_fail import check_retry_replaces_the_committed_part, fail_after_local_rename_once
from tests.wire_server import Reply, chat_completion, serve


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


_POSIX_NON_ROOT = pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permission bits; root bypasses them")


@_POSIX_NON_ROOT
@pytest.mark.anyio
async def test_failed_sink_write_keeps_the_batch_for_the_next_flush(tmp_path: Path) -> None:
    """A transient write failure must not drop observations that were already paid for."""
    sink_dir = tmp_path / "out"
    sink_dir.mkdir()
    writer = _StreamingObservationWriter(ObservationSink(sink_dir / "obs.jsonl"), run_id="run1", shard_index=0, max_buffer=10, max_age_s=60)
    await writer.add(_obs("a", "run1"))
    await writer.add(_obs("b", "run1"))
    sink_dir.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            await writer.flush()
    finally:
        sink_dir.chmod(0o755)
    await writer.flush()
    assert sorted(o.record_id for o in ObservationSink(sink_dir / "obs.jsonl").read_observations_sync()) == ["a", "b"]
    assert writer.written == 2


@_POSIX_NON_ROOT
def test_cli_names_the_sink_error_instead_of_an_exception_group(tmp_path: Path) -> None:
    (tmp_path / "corpus.jsonl").write_text('{"record_id": "r0", "content": "x"}\n', encoding="utf-8")
    out = tmp_path / "out"
    (out / "manifests").mkdir(parents=True)
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = tmp_path / "buttermilk.yaml"
        cfg.write_text(
            f"corpus: corpus.jsonl\nsink: out/obs.jsonl\nparams: {{temperature: 0.0, max_tokens: 8}}\n"
            f'endpoints:\n  - {{id: m, model: vendor/m, base_url: "{srv.base_url}"}}\n',
            encoding="utf-8",
        )
        out.chmod(0o555)  # manifests/ stays writable; observation parts cannot be created
        try:
            proc = subprocess.run(
                [str(Path(sys.executable).parent / "buttermilk"), "collect", "--config", str(cfg)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        finally:
            out.chmod(0o755)
    assert proc.returncode == 1, proc.stderr
    assert "Error: PermissionError" in proc.stderr
    assert "ExceptionGroup" not in proc.stderr


@pytest.mark.anyio
@pytest.mark.parametrize("layout", ["obs.jsonl", "obs.jsonl.gz", "dir"])
async def test_retry_after_a_committed_but_failed_write_replaces_the_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str) -> None:
    fail_after_local_rename_once(monkeypatch)
    sink = ObservationSink(tmp_path / "out" / layout if layout != "dir" else tmp_path / "out")
    await check_retry_replaces_the_committed_part(sink, _obs)


@pytest.mark.parametrize("layout", ["stem", "directory"])
def test_new_part_names_carry_a_long_uid(tmp_path: Path, layout: str) -> None:
    """An 8-hex uid collides in long runs (about one in five over 43,200 parts) and a collision replaces a batch."""
    sink = ObservationSink(str(tmp_path / ("obs.jsonl" if layout == "stem" else "out")))
    path = sink._write_observations_sync([_obs("a", "run1")], run_id="run1", shard_index=0)
    uid = Path(path).name.split(".part-0000-")[-1] if layout == "stem" else Path(path).name.removeprefix("part-0000-")
    uid = uid.split(".")[0]
    assert len(uid) >= 16
    assert all(ch in "0123456789abcdef" for ch in uid)


@pytest.mark.anyio
@pytest.mark.parametrize("layout", ["stem", "directory"])
async def test_sinks_with_legacy_8_hex_part_names_are_still_read_and_resumed(tmp_path: Path, layout: str) -> None:
    sink_uri = tmp_path / ("obs.jsonl" if layout == "stem" else "out")
    records = [Record(record_id="a", content="x")]
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        ep = LLMEndpoint(id="m", model="vendor/m", base_url=srv.base_url, params=GenerationParams(temperature=0.0, max_tokens=8))
        await buttermilk.collect(records=records, endpoints=[ep], sink=sink_uri)
        parts = list(tmp_path.rglob("*part-*.jsonl*"))
        assert len(parts) == 1
        # Rename the part as an earlier release would have named it: an 8-hex uid.
        part = parts[0]
        prefix, _, rest = part.name.partition("part-0000-")
        suffix = rest[rest.index(".") :]
        part.rename(part.with_name(f"{prefix}part-0000-0123abcd{suffix}"))
        assert len(ObservationSink(str(sink_uri)).read_observations_sync()) == 1
        again = await buttermilk.collect(records=records, endpoints=[ep], sink=sink_uri)
        assert len(srv.requests) == 1
    assert again.skipped_backfill == 1
