# SPDX-License-Identifier: GPL-3.0-or-later
"""Backfill must not silently treat cells as done when the endpoint's methodology changed under the same id."""

from __future__ import annotations

from pathlib import Path

import pytest

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio


def _ep(base_url: str, *, temperature: float = 0.0, model: str = "vendor/model_alias") -> LLMEndpoint:
    return LLMEndpoint(
        id="model_alias",
        model=model,
        base_url=base_url,
        params=GenerationParams(temperature=temperature, max_tokens=8),
        backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1),
    )


RECORDS = [Record(record_id=f"r{i}", content=f"t{i}") for i in range(3)]


@pytest.mark.parametrize("change", ["temperature", "model"])
async def test_changed_endpoint_config_under_same_id_fails_instead_of_skipping(tmp_path: Path, change: str) -> None:
    sink = tmp_path / "obs.jsonl"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url)], sink=sink)
        changed = _ep(srv.base_url, temperature=0.9) if change == "temperature" else _ep(srv.base_url, model="vendor/other")
        with pytest.raises(ValueError, match=r"model_alias.*changed"):
            await buttermilk.collect(records=RECORDS, endpoints=[changed], sink=sink)
        with pytest.raises(ValueError, match="changed"):
            await buttermilk.collect(records=RECORDS, endpoints=[changed], sink=sink, dry_run=True)
        assert len(srv.requests) == 3
        # Opting out of backfill is an explicit choice and still works.
        res = await buttermilk.collect(records=RECORDS, endpoints=[changed], sink=sink, backfill=False)
    assert res.ok_count == 3


async def test_unchanged_config_still_backfills(tmp_path: Path) -> None:
    sink = tmp_path / "obs.jsonl"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        await buttermilk.collect(records=RECORDS[:2], endpoints=[_ep(srv.base_url)], sink=sink)
        res = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url)], sink=sink)
    assert res.skipped_backfill == 2
    assert res.ok_count == 1
