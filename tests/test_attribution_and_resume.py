# SPDX-License-Identifier: GPL-3.0-or-later
"""Every planned cell yields exactly one correctly attributed observation, under concurrency, failure, and interruption."""

from __future__ import annotations

import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import anyio
import pytest

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Observation
from tests.wire_server import Reply, WireRequest, chat_completion, serve

pytestmark = pytest.mark.anyio
REPO_ROOT = Path(__file__).resolve().parents[1]

_USER_RE = re.compile(r"ID=(?P<rid>\S+) CRIT=(?P<crit>\S+) PROMPT=(?P<prompt>\S+)")


def _echo_responder(*, fail_ids: set[str] | None = None, max_delay_s: float = 0.03, seed: int = 7) -> Any:
    """Answer with a body that names exactly which (model, record, criterion, prompt) the server saw."""
    rng = random.Random(seed)
    lock = threading.Lock()

    def responder(req: WireRequest) -> Reply:
        body = req.json()
        match = _USER_RE.search(body["messages"][-1]["content"])
        assert match, body
        with lock:
            delay = rng.uniform(0, max_delay_s)
        seen = {"model": body["model"], **match.groupdict()}
        if fail_ids and match["rid"] in fail_ids:
            return Reply.json({"error": {"message": "synthetic", "seen": seen}}, status=500, delay_s=delay)
        return Reply.json(chat_completion(json.dumps(seen), model=body["model"]), delay_s=delay)

    return responder


def _endpoints(base_url: str) -> list[LLMEndpoint]:
    return [
        LLMEndpoint(
            id=alias,
            model=f"vendor/{alias}",
            base_url=base_url,
            params=GenerationParams(temperature=0.0, max_tokens=8),
            backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1),
        )
        for alias in ("flagship", "fast")
    ]


def _write_study(tmp_path: Path, n_records: int) -> Path:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "".join(json.dumps({"record_id": f"rec{i:04d}", "content": f"text {i}", "gold": f"g{i}"}) + "\n" for i in range(n_records)), encoding="utf-8"
    )
    return corpus


def _check_attribution(observations: list[Observation]) -> None:
    for o in observations:
        if o.status != "ok":
            continue
        assert isinstance(o.raw_response, dict)
        seen = json.loads(o.raw_response["choices"][0]["message"]["content"])
        assert seen["rid"] == o.record_id, (seen, o.record_id)
        assert seen["crit"] == o.criterion
        assert seen["prompt"] == o.prompt_id.split("/")[-1].removesuffix(".j2") if o.prompt_id else False
        assert seen["model"] == f"vendor/{o.endpoint_id}"
        assert o.provider_model_id == seen["model"]


def _prompts(tmp_path: Path) -> list[str]:
    paths = []
    for name in ("p1", "p2"):
        path = tmp_path / f"{name}.j2"
        path.write_text(f"ID={{{{ record_id }}}} CRIT={{{{ criterion }}}} PROMPT={name} {{{{ content }}}}", encoding="utf-8")
        paths.append(str(path))
    return paths


async def test_high_concurrency_shuffled_latency_exactly_one_correct_observation_per_cell(tmp_path: Path) -> None:
    corpus = _write_study(tmp_path, 25)
    failing = {"rec0003", "rec0017"}
    with serve(_echo_responder(fail_ids=failing)) as srv:
        res = await buttermilk.collect(
            corpus=str(corpus),
            endpoints=_endpoints(srv.base_url),
            prompts=_prompts(tmp_path),
            criteria=["clarity", "accuracy"],
            repeats=3,
            concurrency=64,
            reference_fields=["gold"],
            sink=tmp_path / "out" / "obs.jsonl.gz",
        )
        n_requests = len(srv.requests)
    cells = 2 * 2 * 2 * 25 * 3  # endpoints x criteria x prompts x records x repeats
    assert n_requests == cells
    assert res.observations_written == cells
    expected_errors = 2 * 2 * 2 * len(failing) * 3
    assert res.error_count == expected_errors
    assert res.ok_count == cells - expected_errors

    stored = buttermilk.ObservationSink(tmp_path / "out" / "obs.jsonl.gz").read_observations_sync()
    assert len(stored) == cells
    keys = Counter(o.backfill_key for o in stored)
    assert len(keys) == cells
    assert set(keys.values()) == {1}
    assert len({o.observation_id for o in stored}) == cells
    assert {o.repeat_idx for o in stored} == {0, 1, 2}
    assert all((o.status == "error") == (o.record_id in failing) for o in stored)
    assert all(o.error_type == "HTTPStatusError" and o.raw_response["error"]["seen"]["rid"] == o.record_id for o in stored if o.status == "error")  # type: ignore[index]
    _check_attribution(stored)

    # Backfill re-runs exactly the failed cells once they succeed, and nothing else (same server, now healthy).
    with serve(_echo_responder(fail_ids=failing)) as srv:
        res1 = await buttermilk.collect(
            corpus=str(corpus),
            endpoints=_endpoints(srv.base_url),
            prompts=_prompts(tmp_path),
            criteria=["clarity", "accuracy"],
            repeats=3,
            concurrency=64,
            reference_fields=["gold"],
            sink=tmp_path / "out2" / "obs.jsonl.gz",
        )
        assert res1.error_count == expected_errors
        srv.set_responder(_echo_responder())
        before = len(srv.requests)
        res2 = await buttermilk.collect(
            corpus=str(corpus),
            endpoints=_endpoints(srv.base_url),
            prompts=_prompts(tmp_path),
            criteria=["clarity", "accuracy"],
            repeats=3,
            concurrency=64,
            reference_fields=["gold"],
            sink=tmp_path / "out2" / "obs.jsonl.gz",
        )
        assert len(srv.requests) - before == expected_errors
    assert res2.skipped_backfill == cells - expected_errors
    ok_keys = Counter(o.backfill_key for o in buttermilk.ObservationSink(tmp_path / "out2" / "obs.jsonl.gz").read_observations_sync(status="ok"))
    assert len(ok_keys) == cells
    assert set(ok_keys.values()) == {1}


async def test_cancelling_a_run_keeps_completed_observations_and_resume_finishes_without_duplicates(tmp_path: Path) -> None:
    corpus = _write_study(tmp_path, 40)
    sink = tmp_path / "obs.jsonl"
    with serve(_echo_responder(max_delay_s=0.05)) as srv:
        endpoints = _endpoints(srv.base_url)[:1]
        with anyio.move_on_after(0.6):
            await buttermilk.collect(
                corpus=str(corpus), endpoints=endpoints, prompts=_prompts(tmp_path)[:1], criteria=["c"], concurrency=4, sink=sink
            )
        answered_before_cancel = len(srv.requests)
        partial = buttermilk.ObservationSink(sink).read_observations_sync()
        assert 0 < len(partial) < 40, "test needs the cancel to land mid-run"
        # Everything that completed was flushed on cancellation (requests in flight at cancel time may be lost).
        assert len(partial) >= answered_before_cancel - 4
        res = await buttermilk.collect(
            corpus=str(corpus), endpoints=endpoints, prompts=_prompts(tmp_path)[:1], criteria=["c"], concurrency=4, sink=sink
        )
    assert res.skipped_backfill == len(partial)
    final = buttermilk.ObservationSink(sink).read_observations_sync()
    assert sorted(o.record_id for o in final) == sorted(f"rec{i:04d}" for i in range(40))
    _check_attribution(final)


_KILL_SCRIPT = """
import sys, anyio, buttermilk
from buttermilk import LLMEndpoint, GenerationParams, BackoffConfig
base_url, corpus, sink, prompt = sys.argv[1:5]
ep = LLMEndpoint(id="flagship", model="vendor/flagship", base_url=base_url, params=GenerationParams(temperature=0.0, max_tokens=8),
                 backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1))
res = anyio.run(lambda: buttermilk.collect(corpus=corpus, endpoints=[ep], prompts=[prompt], criteria=["c"], concurrency=4, sink=sink))
print("DONE", res.observations_written, flush=True)
"""


def _part_files(sink_dir: Path) -> list[Path]:
    return sorted(p for p in sink_dir.iterdir() if p.name.startswith("obs.") and ".part-" in p.name)


def _run_until_partially_persisted(tmp_path: Path, base_url: str, corpus: Path, sink: Path, sig: int) -> subprocess.CompletedProcess[str]:
    proc = subprocess.Popen(
        [sys.executable, "-c", _KILL_SCRIPT, base_url, str(corpus), str(sink), _prompts(tmp_path)[0]],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    deadline = time.monotonic() + 30
    while not _part_files(sink.parent) and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.3)
    proc.send_signal(sig)
    out, err = proc.communicate(timeout=30)
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM, signal.SIGINT], ids=["SIGKILL", "SIGTERM", "SIGINT"])
async def test_killed_process_leaves_no_corrupt_or_duplicate_lines_and_rerun_completes(tmp_path: Path, sig: int) -> None:
    n = 120
    corpus = _write_study(tmp_path, n)
    sink = tmp_path / "obs.jsonl"
    with serve(_echo_responder(max_delay_s=0.08)) as srv:
        proc = _run_until_partially_persisted(tmp_path, srv.base_url, corpus, sink, sig)
        assert "DONE" not in proc.stdout, "process finished before it was signalled; test did not interrupt anything"
        answered = len(srv.requests)

        # Every persisted line parses; no temp files are mistaken for parts.
        partial = buttermilk.ObservationSink(sink).read_observations_sync()
        assert 0 < len(partial) < n
        assert len({o.backfill_key for o in partial}) == len(partial)
        if sig == signal.SIGINT:
            # Ctrl-C cancels the run, which flushes every completed observation before exiting.
            # (SIGTERM is only converted to a graceful stop by the CLI; a bare Python process dies like SIGKILL.)
            assert len(partial) >= answered - 4, (len(partial), answered)

        res = await buttermilk.collect(
            corpus=str(corpus),
            endpoints=_endpoints(srv.base_url)[:1],
            prompts=_prompts(tmp_path)[:1],
            criteria=["c"],
            concurrency=8,
            sink=sink,
        )
    assert res.skipped_backfill == len(partial)
    final = buttermilk.ObservationSink(sink).read_observations_sync()
    keys = Counter(o.backfill_key for o in final)
    assert len(keys) == n
    assert set(keys.values()) == {1}
    _check_attribution(final)
    for part in _part_files(tmp_path):
        for line in part.read_text(encoding="utf-8").splitlines():
            json.loads(line)
