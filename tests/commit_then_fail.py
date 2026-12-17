# SPDX-License-Identifier: GPL-3.0-or-later
"""Filesystem-boundary fault: a part-file write lands, then the client is told it failed (lost response, flaky FS).

Used to check that the writer's retry replaces the committed part instead of adding a second copy, on local,
s3 and gs sinks. Only fsspec filesystem methods are patched; buttermilk code runs unmodified.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from typing import Any

import pytest

from buttermilk import Observation, ObservationSink
from buttermilk.runner import _StreamingObservationWriter


def _is_part(path: str) -> bool:
    return ".part-" in path or "/part-" in path


def fail_after_local_rename_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local sinks commit a part with mv(tmp, final); fail once *after* the rename has happened."""
    from fsspec.implementations.local import LocalFileSystem  # noqa: PLC0415

    original = LocalFileSystem.mv
    state = {"failed": False}

    def mv(self: Any, path1: str, path2: str, **kwargs: Any) -> Any:
        result = original(self, path1, path2, **kwargs)
        if _is_part(str(path2)) and not state["failed"]:
            state["failed"] = True
            raise OSError(5, "I/O error after commit")
        return result

    monkeypatch.setattr(LocalFileSystem, "mv", mv)


def fail_after_object_upload_once(monkeypatch: pytest.MonkeyPatch, fs_cls: type) -> None:
    """Object stores commit a part when the written file is closed; fail once *after* that close."""
    original_open = fs_cls.open
    state = {"failed": False}

    def open_(self: Any, path: str, mode: str = "rb", *args: Any, **kwargs: Any) -> Any:
        handle = original_open(self, path, mode, *args, **kwargs)
        if "w" not in mode or not _is_part(str(path)) or state["failed"]:
            return handle
        real_close = handle.close

        def close() -> None:
            real_close()
            if not state["failed"]:
                state["failed"] = True
                raise OSError(5, "upload committed but the response was lost")

        handle.close = close
        return handle

    monkeypatch.setattr(fs_cls, "open", open_)


async def check_retry_replaces_the_committed_part(sink: ObservationSink, make_obs: Any) -> None:
    """Batch {a, b} commits but reports failure; c arrives; the retry must leave exactly a, b, c in two parts."""
    writer = _StreamingObservationWriter(sink, run_id="run1", shard_index=0, max_buffer=100, max_age_s=600)
    await writer.add(make_obs("a", "run1"))
    await writer.add(make_obs("b", "run1"))
    with pytest.raises(OSError, match=r"I/O error after commit|response was lost"):
        await writer.flush()
    await writer.add(make_obs("c", "run1"))
    await writer.flush()
    rows: list[Observation] = sink.read_observations_sync()
    assert Counter(o.record_id for o in rows) == {"a": 1, "b": 1, "c": 1}
    assert writer.written == 3
    assert len(writer.uris) == 2
    fs = sink._fs_and_layout()[0]  # read the raw part files back through the same filesystem
    by_part = sorted(sorted(json.loads(line)["record_id"] for line in _part_text(fs, uri).splitlines()) for uri in writer.uris)
    assert by_part == [["a", "b"], ["c"]], "the retried batch must keep its own name and contents"


def _part_text(fs: Any, uri: str) -> str:
    with fs.open(uri, "rb") as fh:
        payload = fh.read()
    return (gzip.decompress(payload) if uri.endswith(".gz") else payload).decode("utf-8")
