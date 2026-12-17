# SPDX-License-Identifier: GPL-3.0-or-later
"""Backfill must not silently treat cells as done when the endpoint's methodology changed under the same id."""

from __future__ import annotations

from pathlib import Path

import pytest

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record
from tests.wire_server import Reply, WireRequest, chat_completion, serve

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


async def test_changed_config_starts_with_one_no_backfill_run_then_resumes_normally(tmp_path: Path) -> None:
    """Old-config rows must neither trap later runs in refusal nor force --no-backfill (and full re-billing) forever."""
    sink = tmp_path / "obs.jsonl"
    failing = {"r1"}

    def responder(req: WireRequest) -> Reply:
        if req.json()["messages"][-1]["content"] in {f"t{r[1:]}" for r in failing}:
            return Reply.json({"error": {"message": "transient"}}, status=500)
        return Reply.json(chat_completion("ok"))

    with serve(responder) as srv:
        failing_now = set(failing)
        failing.clear()
        await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url)], sink=sink)  # config A, all ok
        new = _ep(srv.base_url, temperature=0.7)
        with pytest.raises(ValueError, match=r"backfill=False / --no-backfill once") as excinfo:
            await buttermilk.collect(records=RECORDS, endpoints=[new], sink=sink)
        assert "re-run normally" in str(excinfo.value)
        assert len(srv.requests) == 3

        failing.update(failing_now)
        started = await buttermilk.collect(records=RECORDS, endpoints=[new], sink=sink, backfill=False)  # config B, r1 fails
        assert (started.ok_count, started.error_count) == (2, 1)
        failing.clear()

        before = len(srv.requests)
        resumed = await buttermilk.collect(records=RECORDS, endpoints=[new], sink=sink)
        assert len(srv.requests) - before == 1, "only the failed config-B cell should be retried"
        assert (resumed.skipped_backfill, resumed.ok_count) == (2, 1)

        again = await buttermilk.collect(records=RECORDS, endpoints=[new], sink=sink, dry_run=True)
        assert again.pending_count == 0

        # Switching back to config A counts only config-A rows as done.
        back = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url)], sink=sink, dry_run=True)
        assert back.pending_count == 0


async def test_new_config_with_only_error_rows_counts_as_started(tmp_path: Path) -> None:
    """A --no-backfill run whose every call failed (e.g. an expired token) has still started the new config."""
    sink = tmp_path / "obs.jsonl"
    state = {"fail": False}

    def responder(_: WireRequest) -> Reply:
        return Reply.json({"error": {"message": "expired"}}, status=401) if state["fail"] else Reply.json(chat_completion("ok"))

    with serve(responder) as srv:
        await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url)], sink=sink)
        new = _ep(srv.base_url, temperature=0.7)
        state["fail"] = True
        failed = await buttermilk.collect(records=RECORDS, endpoints=[new], sink=sink, backfill=False)
        assert failed.error_count == 3
        state["fail"] = False
        res = await buttermilk.collect(records=RECORDS, endpoints=[new], sink=sink)
    assert (res.skipped_backfill, res.ok_count) == (0, 3)


async def test_old_config_with_only_error_rows_does_not_block_a_new_config(tmp_path: Path) -> None:
    """Error rows are never counted as done, so they cannot be mistaken for the new config's results: nothing to refuse."""
    sink = tmp_path / "obs.jsonl"
    state = {"fail": True}

    def responder(_: WireRequest) -> Reply:
        return Reply.json({"error": {"message": "bad key"}}, status=401) if state["fail"] else Reply.json(chat_completion("ok"))

    with serve(responder) as srv:
        old = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url)], sink=sink)
        assert old.error_count == 3
        state["fail"] = False
        new = await buttermilk.collect(records=RECORDS, endpoints=[_ep(srv.base_url, temperature=0.7)], sink=sink)
    assert (new.skipped_backfill, new.ok_count) == (0, 3)
