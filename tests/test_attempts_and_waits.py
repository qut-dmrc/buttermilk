# SPDX-License-Identifier: GPL-3.0-or-later
"""Waiting, retrying and recording every try, against a real loopback server.

Waits go through ``buttermilk.wrapper._sleep``, replaced here by a fake clock that records each wait and returns at
once, so a Retry-After of minutes is tested exactly without the test taking minutes.
"""

from __future__ import annotations

import json
import math
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest

import buttermilk
import buttermilk.wrapper
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Observation, Record
from buttermilk.wrapper import build_http_client
from tests.wire_server import Reply, WireRequest, chat_completion, serve

pytestmark = pytest.mark.anyio

SECRET = "sk-test-not-a-real-key-0123456789"


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(buttermilk.wrapper, "_sleep", fake_sleep)
    return waits


def _sequence(*replies: Reply) -> Any:
    queue = list(replies)
    return lambda _: queue.pop(0) if len(queue) > 1 else queue[0]


def _rate_limited(retry_after: str | None = None) -> Reply:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return Reply.json({"error": {"message": "quota exceeded"}}, status=429, headers=headers)


async def _one(tmp_path: Path, base_url: str, backoff: BackoffConfig, monkeypatch: pytest.MonkeyPatch) -> Observation:
    monkeypatch.setenv("BM_TEST_KEY", SECRET)
    ep = LLMEndpoint(
        id="m", model="vendor/m", base_url=base_url, api_key="${BM_TEST_KEY}", params=GenerationParams(temperature=0.0, max_tokens=8), backoff=backoff
    )
    await buttermilk.collect(records=[Record(record_id="r1", content="Is this allowed?")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    return obs


async def test_a_long_retry_after_is_obeyed_in_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    with serve(_sequence(_rate_limited("120"), Reply.json(chat_completion("fine")))) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(max_attempts=1), monkeypatch)
    assert clock == [120.0]  # not capped, not shortened
    assert (obs.status, obs.attempt, len(srv.requests)) == ("ok", 2, 2)  # max_attempts=1: a 429 uses no tries
    (failed,) = obs.failed_attempts or []
    assert (failed.http_status, failed.wait_s, failed.body) == (429, 120.0, {"error": {"message": "quota exceeded"}})
    assert failed.response_headers is not None
    assert failed.response_headers["retry-after"] == "120"


async def test_a_retry_after_above_the_cap_and_the_default_budget_are_both_obeyed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    assert (BackoffConfig().max_delay_s, BackoffConfig().max_wait_s) == (60.0, 3600.0)
    with serve(_sequence(_rate_limited("1800"), _rate_limited("1800"), Reply.json(chat_completion("fine")))) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(), monkeypatch)
    assert (obs.status, clock) == ("ok", [1800.0, 1800.0])  # far above max_delay_s: the cap applies to our own waits only
    # One line per 429, before its wait: the platform's message, the wait, and the call's total waited so far.
    logged = [json.loads(line) for line in capsys.readouterr().err.splitlines() if '"attempt_failed"' in line]
    assert [(e["http_status"], e["message"], e["wait_s"], e["waited_s"]) for e in logged] == [
        (429, "quota exceeded", 1800.0, 1800.0),
        (429, "quota exceeded", 1800.0, 3600.0),
    ]


async def test_a_429_loop_without_retry_after_stops_at_the_default_budget_and_is_saved_as_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    with serve(lambda _: _rate_limited()) as srv:  # an exhausted daily quota: 429 for ever, no Retry-After
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(), monkeypatch)
    assert (obs.status, obs.error_class, obs.http_status) == ("error", "http", 429)
    assert sum(clock) <= 3600.0
    assert len(srv.requests) == len(clock) + 1  # nothing was sent early
    assert 3600.0 - sum(clock) < 60.0  # it stopped because the next wait (at most 60 s) would not fit


async def test_max_wait_s_none_keeps_waiting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    replies = [_rate_limited("3600")] * 3 + [Reply.json(chat_completion("fine"))]
    with serve(_sequence(*replies)) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(max_wait_s=None), monkeypatch)
    assert (obs.status, clock) == ("ok", [3600.0] * 3)  # 3 h in all, with no budget


async def test_each_wait_without_retry_after_is_capped_and_floats_stay_finite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    replies = [_rate_limited()] * 200 + [Reply.json(chat_completion("fine"))]
    with serve(_sequence(*replies)) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(initial_delay_s=5.0, max_wait_s=None), monkeypatch)
    assert (obs.status, len(clock)) == ("ok", 200)
    assert all(math.isfinite(wait) and wait > 0 for wait in clock)
    assert max(clock) <= 60.0
    assert all(wait >= 30.0 for wait in clock[4:])  # from the fifth wait the base is the 60 s cap, jittered down by at most half


async def test_without_retry_after_waits_double_up_to_the_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    replies = [_rate_limited()] * 7 + [Reply.json(chat_completion("fine"))]
    with serve(_sequence(*replies)) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(initial_delay_s=5.0, max_delay_s=60.0), monkeypatch)
    assert obs.status == "ok"
    assert len(clock) == 7
    for wait, base in zip(clock, [5.0, 10.0, 20.0, 40.0, 60.0, 60.0, 60.0], strict=True):  # base doubles per wait; jittered down by at most half
        assert base * 0.5 <= wait <= base
    assert [a.wait_s for a in obs.failed_attempts or []] == clock


async def test_doubling_counts_waits_not_time_so_a_long_retry_after_does_not_inflate_the_next_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    with serve(_sequence(_rate_limited("1000"), _rate_limited(), Reply.json(chat_completion("fine")))) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(initial_delay_s=5.0), monkeypatch)
    assert obs.status == "ok"
    assert clock[0] == 1000.0
    assert 5.0 <= clock[1] <= 10.0  # the second wait: base 10 s, not 1005 s


async def test_when_the_next_wait_would_overrun_the_budget_the_429_is_saved_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    with serve(_sequence(_rate_limited("400"), _rate_limited("400"), Reply.json(chat_completion("never sent")))) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(max_wait_s=600.0), monkeypatch)
    assert clock == [400.0]  # the second 400 s would overrun 600 s: no shortened wait, no early request
    assert len(srv.requests) == 2
    assert (obs.status, obs.error_class, obs.http_status) == ("error", "http", 429)
    assert [(a.http_status, a.wait_s) for a in obs.failed_attempts or []] == [(429, 400.0), (429, None)]
    stopped = [json.loads(line) for line in capsys.readouterr().err.splitlines() if '"retry_stopped"' in line]
    assert [(s["reason"], s["wait_s"], s["waited_s"]) for s in stopped] == [("max_wait_s", 400.0, 400.0)]


async def test_rate_limits_do_not_use_up_the_tries_for_server_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    server_error = Reply.json({"error": {"message": "internal"}}, status=500)
    replies = [_rate_limited("1"), server_error, _rate_limited("1"), _rate_limited("1"), server_error, Reply.json(chat_completion("x"))]
    with serve(_sequence(*replies)) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(initial_delay_s=0.5, max_attempts=2), monkeypatch)
    # max_attempts=2 allows one retry after a 500; the three 429s spend none of it, so the second 500 is the last try.
    assert len(srv.requests) == 5
    assert (obs.status, obs.http_status, obs.attempt) == ("error", 500, 5)
    assert [a.http_status for a in obs.failed_attempts or []] == [429, 500, 429, 429, 500]
    assert (obs.failed_attempts or [])[-1].wait_s is None


async def test_overloaded_529_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    overloaded = Reply.json({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}, status=529)
    with serve(_sequence(overloaded, Reply.json(chat_completion("fine")))) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(max_attempts=2), monkeypatch)
    assert (obs.status, obs.attempt) == ("ok", 2)
    assert [a.http_status for a in obs.failed_attempts or []] == [529]


async def test_a_timeout_then_a_refusal_keeps_both_on_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    refused = chat_completion(None, finish_reason="content_filter")
    with serve(_sequence(Reply.json(chat_completion("late"), delay_s=0.6), Reply.json(refused))) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(initial_delay_s=1.0, read_timeout_s=0.2), monkeypatch)
    assert (obs.status, obs.error_class, obs.error_type, obs.attempt) == ("error", "refusal", "content_filter", 2)
    assert obs.raw_response == refused
    (timed_out,) = obs.failed_attempts or []
    assert (timed_out.error_type, timed_out.http_status, timed_out.wait_s) == ("ReadTimeout", None, clock[0])
    logged = [json.loads(line) for line in capsys.readouterr().err.splitlines() if '"attempt_failed"' in line]
    assert [(entry["error_type"], entry["record_id"]) for entry in logged] == [("ReadTimeout", "r1")]


async def test_the_exact_request_body_is_saved_and_no_secret_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    with serve(_sequence(_rate_limited("2"), Reply.json(chat_completion("fine")))) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(), monkeypatch)
    (sent,) = obs.requests or []
    assert sent.method == "POST"
    assert sent.url == f"{srv.base_url}/chat/completions"
    assert sent.body == srv.requests[0].json() == srv.requests[1].json()  # the bytes sent, decoded; both tries identical
    assert (obs.failed_attempts or [])[0].request == 0
    assert SECRET not in obs.model_dump_json()
    assert "authorization" not in obs.model_dump_json().lower()


async def test_http_endpoint_callables_record_every_request_and_failed_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    calls: list[str] = []

    def responder(req: WireRequest) -> Reply:
        calls.append(req.path)
        if req.path == "/score" and calls.count("/score") == 1:
            return Reply.json({"error": "busy"}, status=503)
        return Reply.json({"ok": req.path})

    with serve(responder) as srv:

        async def score(record: Record, client: httpx.AsyncClient) -> dict[str, Any]:
            lookup = (await client.get(f"{srv.base_url}/lookup?id={record.record_id}")).json()
            response = await client.post(f"{srv.base_url}/score", json={"text": record.content, "attributes": ["TOXICITY"]})
            response.raise_for_status()
            return {"lookup": lookup, "score": response.json()}

        endpoint = buttermilk.http_endpoint(score, backoff=BackoffConfig(initial_delay_s=0.1))
        await buttermilk.collect(records=[Record(record_id="r1", content="hi")], endpoints=[endpoint], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert obs.status == "ok"
    assert [(r.method, r.url.removeprefix(srv.base_url), r.body) for r in obs.requests or []] == [
        ("GET", "/lookup", None),  # the query string is left out
        ("POST", "/score", {"text": "hi", "attributes": ["TOXICITY"]}),
    ]
    (failed,) = obs.failed_attempts or []
    assert (failed.request, failed.http_status, failed.body) == (1, 503, {"error": "busy"})
    assert failed.wait_s == clock[0]


async def _callable_run(tmp_path: Path, fn: Any) -> Observation:
    endpoint = buttermilk.http_endpoint(fn, backoff=BackoffConfig(initial_delay_s=0.1))
    await buttermilk.collect(records=[Record(record_id="r1", content="hi")], endpoints=[endpoint], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    return obs


def _busy_once() -> Any:
    return _sequence(Reply.json({"error": "busy"}, status=503), Reply.json({"ok": True}))


async def test_a_callable_uploading_a_file_is_recorded_and_retried_with_the_same_bytes(tmp_path: Path, clock: list[float]) -> None:
    with serve(_busy_once()) as srv:

        async def upload(record: Record, client: httpx.AsyncClient) -> dict[str, Any]:
            response = await client.post(f"{srv.base_url}/upload", files={"file": ("post.txt", record.content.encode(), "text/plain")})
            response.raise_for_status()
            return dict(response.json())

        obs = await _callable_run(tmp_path, upload)
    assert obs.status == "ok"
    first, second = srv.requests
    assert first.body == second.body
    assert b'filename="post.txt"' in first.body
    ((sent,), (failed,)) = obs.requests or [], obs.failed_attempts or []
    assert sent.body == first.body.decode()  # the exact bytes sent
    assert (failed.request, failed.http_status) == (0, 503)


async def test_a_callable_streaming_its_body_is_recorded_and_retried_with_the_same_bytes(tmp_path: Path, clock: list[float]) -> None:
    with serve(_busy_once()) as srv:

        async def stream(record: Record, client: httpx.AsyncClient) -> dict[str, Any]:
            async def chunks() -> Any:
                yield b'{"text": '
                yield json.dumps(record.content).encode() + b"}"

            response = await client.post(f"{srv.base_url}/score", content=chunks())
            response.raise_for_status()
            return dict(response.json())

        obs = await _callable_run(tmp_path, stream)
    assert obs.status == "ok"
    assert [r.body for r in srv.requests] == [b'{"text": "hi"}'] * 2
    ((sent,), (failed,)) = obs.requests or [], obs.failed_attempts or []
    assert (sent.body, failed.request, failed.http_status) == ({"text": "hi"}, 0, 503)


async def test_many_sequential_requests_each_get_their_own_record(tmp_path: Path, clock: list[float]) -> None:
    seen: dict[int, int] = {}

    def responder(req: WireRequest) -> Reply:
        n = req.json()["n"]
        seen[n] = seen.get(n, 0) + 1
        return Reply.json({"error": "busy"}, status=500) if n % 50 == 7 and seen[n] == 1 else Reply.json({"n": n})

    with serve(responder) as srv:

        async def many(record: Record, client: httpx.AsyncClient) -> dict[str, Any]:
            for n in range(200):
                (await client.post(f"{srv.base_url}/score", json={"n": n})).raise_for_status()
            return {"done": True}

        obs = await _callable_run(tmp_path, many)
    assert obs.status == "ok"
    assert [r.body for r in obs.requests or []] == [{"n": n} for n in range(200)]
    failed = obs.failed_attempts or []
    assert [(obs.requests or [])[f.request].body for f in failed] == [{"n": n} for n in (7, 57, 107, 157)]


async def test_an_echoed_key_is_redacted_in_the_log_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    echoed = Reply.json({"error": {"message": f"Incorrect API key provided: {SECRET}"}}, status=401)
    with serve(lambda _: echoed) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(), monkeypatch)
    assert obs.status == "error"
    logged = [json.loads(line) for line in capsys.readouterr().err.splitlines() if '"attempt_failed"' in line]
    assert [e["http_status"] for e in logged] == [401]
    assert "Incorrect API key provided" in logged[0]["message"]
    assert SECRET not in json.dumps(logged)
    assert SECRET not in (obs.error_message or "")


async def test_waiting_for_a_free_connection_never_times_out(tmp_path: Path) -> None:
    # One connection, two cells, each answer slower than the connect limit: the second cell waits in our own pool.
    backoff = BackoffConfig(max_attempts=1, connect_timeout_s=0.1)
    with serve(lambda _: Reply.json(chat_completion("slow"), delay_s=0.3)) as srv:
        ep = LLMEndpoint(id="m", model="vendor/m", base_url=srv.base_url, params=GenerationParams(temperature=0.0, max_tokens=8), backoff=backoff)
        records = [Record(record_id=f"r{i}", content="x") for i in range(2)]
        res = await buttermilk.collect(records=records, endpoints=[ep], sink=tmp_path / "o.jsonl", concurrency=1)
    assert (res.ok_count, res.error_count) == (2, 0)


async def test_connections_use_tcp_keepalive() -> None:
    with serve(lambda _: Reply.json({"ok": True})) as srv:
        async with build_http_client(headers={}, policy=BackoffConfig(), concurrency=1) as client:
            response = await client.get(srv.base_url)
            sock = response.extensions["network_stream"].get_extra_info("socket")
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
            if hasattr(socket, "TCP_KEEPIDLE"):
                assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 60


async def test_a_peer_that_closes_the_connection_is_noticed_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    with serve(lambda _: Reply(mode="reset", delay_s=0.2)) as srv:
        obs = await _one(tmp_path, srv.base_url, BackoffConfig(max_attempts=2), monkeypatch)
    assert obs.status == "error"
    assert obs.error_class == "connection"
    assert [a.error_type for a in obs.failed_attempts or []] == [obs.error_type, obs.error_type]


def test_rows_written_before_2_2_0_still_load(tmp_path: Path) -> None:
    row = {
        "schema_version": "2.1.0",
        "observation_id": "o",
        "run_id": "r",
        "manifest_id": "m",
        "record_id": "r1",
        "record_hash": "h",
        "record_hashes": [{"record_id": "r1", "record_hash": "h"}],
        "endpoint_id": "e",
        "endpoint_kind": "llm",
        "model_alias": "e",
        "provider_model_id": "e",
        "repeat_idx": 0,
        "status": "ok",
        "raw_response": {"choices": []},
        "latency_ms": 1,
        "observed_at": "2026-12-01T00:00:00Z",
    }
    obs = Observation.model_validate(row)
    assert (obs.requests, obs.failed_attempts) == (None, None)
