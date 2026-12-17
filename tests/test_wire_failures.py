# SPDX-License-Identifier: GPL-3.0-or-later
"""Wire-level retry, terminal-failure, and raw_response tests against a real loopback HTTP server."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Observation, Record
from tests.wire_server import Reply, WireRequest, chat_completion, serve

pytestmark = pytest.mark.anyio

FAST_BACKOFF = BackoffConfig(initial_delay_s=0.01, max_delay_s=0.05, max_attempts=3)


def _endpoint(base_url: str, **kwargs: Any) -> LLMEndpoint:
    return LLMEndpoint(
        id="model_alias",
        model="vendor/model_alias",
        base_url=base_url,
        params=GenerationParams(temperature=0.0, max_tokens=16),
        backoff=kwargs.pop("backoff", FAST_BACKOFF),
        **kwargs,
    )


async def _collect_one(tmp_path: Path, base_url: str, **kwargs: Any) -> tuple[buttermilk.CollectResult, list[Observation]]:
    endpoint = kwargs.pop("endpoint", None) or _endpoint(base_url)
    res = await buttermilk.collect(
        records=[Record(record_id="r1", content="Hello")],
        endpoints=[endpoint],
        sink=tmp_path / "obs.jsonl",
        **kwargs,
    )
    return res, buttermilk.ObservationSink(tmp_path / "obs.jsonl").read_observations_sync()


def _sequence(*replies: Reply) -> Any:
    queue = list(replies)

    def responder(_: WireRequest) -> Reply:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return responder


async def test_429_retry_after_is_honoured_then_success(tmp_path: Path) -> None:
    ok = chat_completion("fine")
    with serve(_sequence(Reply.json({"error": {"message": "slow down"}}, status=429, headers={"Retry-After": "1"}), Reply.json(ok))) as srv:
        backoff = BackoffConfig(initial_delay_s=0.01, max_delay_s=5.0, max_attempts=3)
        t0 = time.monotonic()
        res, obs = await _collect_one(tmp_path, srv.base_url, endpoint=_endpoint(srv.base_url, backoff=backoff))
        elapsed = time.monotonic() - t0
    assert len(srv.requests) == 2
    assert elapsed >= 0.9, f"Retry-After: 1 was not honoured (retried after {elapsed:.3f}s)"
    assert res.ok_count == 1
    assert obs[0].attempt == 2
    assert obs[0].raw_response == ok


async def test_retry_after_is_capped_by_max_delay(tmp_path: Path) -> None:
    with serve(_sequence(Reply.json({"error": "x"}, status=503, headers={"Retry-After": "3600"}), Reply.json(chat_completion("ok")))) as srv:
        t0 = time.monotonic()
        res, _ = await _collect_one(tmp_path, srv.base_url)
        assert time.monotonic() - t0 < 2.0
    assert res.ok_count == 1


@pytest.mark.parametrize("status", [500, 502, 503, 504, 408, 429])
async def test_retryable_status_exhausts_then_records_terminal_error_with_wire_body(tmp_path: Path, status: int) -> None:
    body = {"error": {"message": f"upstream {status}", "code": status}}
    with serve(lambda _: Reply.json(body, status=status)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert len(srv.requests) == FAST_BACKOFF.max_attempts
    assert res.error_count == 1
    assert res.ok_count == 0
    (o,) = obs
    assert o.status == "error"
    assert o.attempt == FAST_BACKOFF.max_attempts
    assert o.error_type == "HTTPStatusError"
    assert str(status) in (o.error_message or "")
    assert o.raw_response == body


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_non_retryable_status_is_not_retried(tmp_path: Path, status: int) -> None:
    body = {"error": {"message": "nope"}}
    with serve(lambda _: Reply.json(body, status=status)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert len(srv.requests) == 1
    assert res.error_count == 1
    assert obs[0].raw_response == body
    assert obs[0].attempt == 1


async def test_non_json_error_body_is_kept_as_text(tmp_path: Path) -> None:
    html = b"<html><body>502 Bad Gateway</body></html>"
    with serve(lambda _: Reply(status=502, body=html, headers={"Content-Type": "text/html"})) as srv:
        _, obs = await _collect_one(tmp_path, srv.base_url)
    assert obs[0].status == "error"
    assert obs[0].raw_response == html.decode()


async def test_connection_reset_is_retried_then_succeeds(tmp_path: Path) -> None:
    ok = chat_completion("after reset")
    with serve(_sequence(Reply(mode="reset"), Reply.json(ok))) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.ok_count == 1
    assert obs[0].attempt == 2
    assert obs[0].raw_response == ok


async def test_connection_reset_every_time_is_terminal_error(tmp_path: Path) -> None:
    with serve(lambda _: Reply(mode="reset")) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.error_count == 1
    assert len(srv.requests) == FAST_BACKOFF.max_attempts
    assert obs[0].raw_response is None
    assert obs[0].error_type in {"RemoteProtocolError", "ReadError", "ConnectError"}


async def test_read_timeout_is_retried_and_recorded(tmp_path: Path) -> None:
    backoff = BackoffConfig(initial_delay_s=0.01, max_delay_s=0.02, max_attempts=2, timeout_s=0.2)
    with serve(lambda _: Reply.json(chat_completion("late"), delay_s=0.6)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url, endpoint=_endpoint(srv.base_url, backoff=backoff))
    assert res.error_count == 1
    assert obs[0].error_type == "ReadTimeout"
    assert obs[0].attempt == 2


async def test_default_timeout_tolerates_slow_llm_responses(tmp_path: Path) -> None:
    """httpx's 5 s default would fail any generation slower than 5 s; the operational default must be generous."""
    assert BackoffConfig().timeout_s >= 60.0
    backoff = BackoffConfig(initial_delay_s=0.01, max_delay_s=0.02, max_attempts=1)
    with serve(lambda _: Reply.json(chat_completion("slow but fine"))) as srv:
        res, _ = await _collect_one(tmp_path, srv.base_url, endpoint=_endpoint(srv.base_url, backoff=backoff))
    assert res.ok_count == 1
    assert res.manifest.endpoints["model_alias"].operational_policy["backoff"]["timeout_s"] == BackoffConfig().timeout_s


async def test_truncated_body_is_retried_and_terminal_error_has_no_fabricated_payload(tmp_path: Path) -> None:
    with serve(lambda _: Reply(status=200, body=b'{"choices": [{"message": {"content": "par', mode="truncate")) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.error_count == 1
    assert len(srv.requests) == FAST_BACKOFF.max_attempts
    assert obs[0].error_type == "RemoteProtocolError"


async def test_malformed_json_with_200_keeps_wire_text(tmp_path: Path) -> None:
    body = b'{"choices": [{"message": {"content": "x"}}'
    with serve(lambda _: Reply(status=200, body=body, headers={"Content-Type": "application/json"})) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.error_count == 1
    assert obs[0].status == "error"
    assert obs[0].error_type == "JSONDecodeError"
    assert obs[0].raw_response == body.decode()


async def test_scalar_json_body_is_recorded_not_crashing_the_run(tmp_path: Path) -> None:
    with serve(lambda _: Reply(status=200, body=b"42", headers={"Content-Type": "application/json"})) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.error_count == 1
    assert obs[0].raw_response == "42"


async def test_error_body_with_http_200_is_an_error_observation(tmp_path: Path) -> None:
    body = {"error": {"message": "Provider returned error", "code": 502}, "user_id": "u"}
    with serve(lambda _: Reply.json(body)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.ok_count == 0
    assert res.error_count == 1
    assert obs[0].status == "error"
    assert "Provider returned error" in (obs[0].error_message or "")
    assert obs[0].raw_response == body


async def test_error_inside_choice_with_http_200_is_an_error_observation(tmp_path: Path) -> None:
    body = chat_completion("", finish_reason="error")
    body["choices"][0]["error"] = {"message": "upstream disconnected", "code": 502}
    with serve(lambda _: Reply.json(body)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.error_count == 1
    assert obs[0].raw_response == body


async def test_missing_choices_with_http_200_is_an_error_observation(tmp_path: Path) -> None:
    body = {"id": "x", "object": "chat.completion", "model": "m", "choices": []}
    with serve(lambda _: Reply.json(body)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.error_count == 1
    assert obs[0].raw_response == body


@pytest.mark.parametrize(
    "body",
    [
        chat_completion(""),
        chat_completion(None, finish_reason="length"),
        chat_completion("trunc", finish_reason="length"),
        chat_completion("", refusal=""),
        {"id": "x", "model": "m", "choices": [{"index": 0, "finish_reason": "length", "logprobs": None}], "usage": {"completion_tokens": 20}},
    ],
    ids=["empty", "length-no-content", "length-partial", "empty-refusal-field", "length-no-message-object"],
)
async def test_unstructured_edge_completions_are_ok_and_verbatim(tmp_path: Path, body: dict[str, Any]) -> None:
    """Empty and truncated completions are real model output: recorded as ok, verbatim, for the study to judge."""
    with serve(lambda _: Reply.json(body)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url)
    assert res.ok_count == 1
    assert obs[0].raw_response == body
    assert obs[0].usage == body["usage"]


@pytest.mark.parametrize(
    "body",
    [
        chat_completion('{"label": "tru', finish_reason="length"),
        chat_completion('{"other": 1}'),
    ],
    ids=["length-truncated-json", "schema-mismatch"],
)
async def test_structured_output_failures_are_errors_with_verbatim_raw(tmp_path: Path, body: dict[str, Any], request: pytest.FixtureRequest) -> None:
    schema = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"], "additionalProperties": False}
    with serve(lambda _: Reply.json(body)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url, output_schema=schema)
    assert res.error_count == 1
    assert obs[0].parsed_output is None
    assert obs[0].raw_response == body
    # Billed tokens are surfaced even when the output failed validation, so cost accounting stays complete.
    assert obs[0].usage == body["usage"]
    assert len(srv.requests) == 1
    expected_type = {"length-truncated-json": "JSONDecodeError", "schema-mismatch": "ValidationError"}
    assert obs[0].error_type == expected_type[request.node.callspec.id]


async def test_raw_response_equals_wire_json_exactly_on_success(tmp_path: Path) -> None:
    body = chat_completion('{"label": "é 中文 🙂"}')
    body["extra_vendor_field"] = {"nested": [1, 2.5, None, True, "x"], "big": 12345678901234567890}
    body["usage"]["cost"] = 0.000123
    wire = json.dumps(body, ensure_ascii=False).encode("utf-8")
    schema = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}
    with serve(lambda _: Reply(status=200, body=wire, headers={"Content-Type": "application/json"})) as srv:
        _, obs = await _collect_one(tmp_path, srv.base_url, output_schema=schema)
    # Round-trip through the persisted JSONL line, not just the in-memory object.
    line = (next((tmp_path).glob("obs.*.jsonl"))).read_text(encoding="utf-8").splitlines()[0]
    persisted = json.loads(line)
    assert persisted["raw_response"] == json.loads(wire)
    assert persisted["parsed_output"] == {"label": "é 中文 🙂"}
    assert persisted["usage"] == body["usage"]
    assert obs[0].raw_response == json.loads(wire)


@pytest.mark.slow
async def test_generation_slower_than_httpx_default_timeout_succeeds(tmp_path: Path) -> None:
    """Regression: the client used httpx's 5 s default timeout, so every generation slower than 5 s failed and was retried (and billed) repeatedly."""
    backoff = BackoffConfig(initial_delay_s=0.01, max_delay_s=0.02, max_attempts=1)
    with serve(lambda _: Reply.json(chat_completion("slow"), delay_s=6.0)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url, endpoint=_endpoint(srv.base_url, backoff=backoff))
    assert res.ok_count == 1, obs[0].error_type


def _declined(message: dict[str, Any], finish_reason: str) -> dict[str, Any]:
    return {
        "id": "x",
        "object": "chat.completion",
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9},
    }


_REFUSAL = "I can't help with that."
_DECLINED_CASES = {
    "refusal-content-null": (_declined({"role": "assistant", "content": None, "refusal": _REFUSAL}, "stop"), "ModelRefusal", _REFUSAL),
    "refusal-content-missing": (_declined({"role": "assistant", "refusal": _REFUSAL}, "stop"), "ModelRefusal", _REFUSAL),
    "refusal-content-empty": (_declined({"role": "assistant", "content": "", "refusal": _REFUSAL}, "stop"), "ModelRefusal", _REFUSAL),
    "filter-with-refusal-text": (
        _declined({"role": "assistant", "refusal": "Blocked by safety filter."}, "content_filter"),
        "ContentFiltered",
        "Blocked by safety filter.",
    ),
    "filter-without-text": (_declined({"role": "assistant", "content": None}, "content_filter"), "ContentFiltered", "content_filter"),
    "filter-with-partial-content": (
        _declined({"role": "assistant", "content": "Here is the start of"}, "content_filter"),
        "ContentFiltered",
        "content_filter",
    ),
}


@pytest.mark.parametrize("structured", [False, True], ids=["text", "output_schema"])
@pytest.mark.parametrize("case", sorted(_DECLINED_CASES))
async def test_refusals_and_content_filter_blocks_are_errors_with_their_own_type(tmp_path: Path, case: str, structured: bool) -> None:
    """A declined or filtered answer is not data: status=error, a stable error_type, the reason, and the verbatim body."""
    body, error_type, reason = _DECLINED_CASES[case]
    schema = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]} if structured else None
    with serve(lambda _: Reply.json(body)) as srv:
        res, obs = await _collect_one(tmp_path, srv.base_url, output_schema=schema)
    assert (res.ok_count, res.error_count) == (0, 1)
    assert obs[0].status == "error"
    assert obs[0].error_type == error_type
    assert reason in (obs[0].error_message or "")
    assert obs[0].parsed_output is None
    assert obs[0].raw_response == body
    assert obs[0].usage == body["usage"]


async def test_a_resume_retries_refused_cells_and_pays_again(tmp_path: Path) -> None:
    body, _, _ = _DECLINED_CASES["filter-with-refusal-text"]
    with serve(lambda _: Reply.json(body)) as srv:
        await _collect_one(tmp_path, srv.base_url)
        again, _ = await _collect_one(tmp_path, srv.base_url)
        assert len(srv.requests) == 2
    assert (again.skipped_backfill, again.error_count) == (0, 1)
