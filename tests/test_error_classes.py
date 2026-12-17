# SPDX-License-Identifier: GPL-3.0-or-later
"""Each failure is classed by where the call failed, never by message text, and keeps what the platform sent.

error_class is the broad class; error_type is the subtype as the platform or httpx gave it; error_message is the
platform's own message when it sent one; raw_response and http_status keep the raw error.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import pytest
from typer.testing import CliRunner

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Observation, Record
from buttermilk.cli import app
from buttermilk.schemas import SCHEMA_VERSION
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio
# max_wait_s below the first wait: a 429 is returned at once, not waited out.
ONE_TRY = BackoffConfig(initial_delay_s=0.001, max_attempts=1, max_wait_s=0.0001, read_timeout_s=2.0)
SCHEMA = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}
REFUSAL = "I can't help with that."


def _ep(base_url: str) -> LLMEndpoint:
    return LLMEndpoint(id="m", model="vendor/m", base_url=base_url, params=GenerationParams(temperature=0.0, max_tokens=8), backoff=ONE_TRY)


async def _one(tmp_path: Path, endpoint: Any, **kwargs: Any) -> Observation:
    await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[endpoint], sink=tmp_path / "o.jsonl", **kwargs)
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    return obs


def _choice_body(message: dict[str, Any] | None, finish_reason: str) -> dict[str, Any]:
    choice: dict[str, Any] = {"index": 0, "finish_reason": finish_reason}
    if message is not None:
        choice["message"] = message
    return {"id": "x", "model": "m", "choices": [choice], "usage": {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9}}


async def test_connection_class_keeps_the_httpx_exception_name(tmp_path: Path) -> None:
    with socket.socket() as sock:  # a port nothing listens on
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    obs = await _one(tmp_path, _ep(f"http://127.0.0.1:{port}/v1"))
    assert (obs.status, obs.error_class, obs.error_type, obs.http_status) == ("error", "connection", "ConnectError", None)
    assert obs.raw_response is None


async def test_read_timeout_is_a_connection_error(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("late"), delay_s=1.0)) as srv:
        ep = _ep(srv.base_url).model_copy(update={"backoff": ONE_TRY.model_copy(update={"read_timeout_s": 0.2})})
        obs = await _one(tmp_path, ep)
    assert (obs.error_class, obs.error_type) == ("connection", "ReadTimeout")


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (Reply.json({"error": {"message": "Invalid model id", "code": 400}}, status=400), "Invalid model id"),
        (Reply.json({"error": "quota exhausted"}, status=400), "quota exhausted"),
        (Reply.json({"message": "Bad request body"}, status=400), "Bad request body"),
        (Reply(status=400, body=b"plain text from the gateway"), "plain text from the gateway"),
        (Reply(status=400), "Bad Request"),
    ],
    ids=["error-object", "error-string", "top-level-message", "text-body", "empty-body"],
)
async def test_http_class_keeps_the_status_and_the_platforms_message(tmp_path: Path, reply: Reply, message: str) -> None:
    with serve(lambda _: reply) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url))
    assert (obs.error_class, obs.error_type, obs.http_status) == ("http", "400", 400)
    assert obs.error_message == message
    assert "http://" not in (obs.error_message or "")  # not httpx's wrapper text with the URL


@pytest.mark.parametrize(
    ("body", "error_type", "message"),
    [
        ({"error": {"message": "Provider returned error", "code": 502}}, "502", "Provider returned error"),
        ({"error": {"message": "overloaded", "type": "overloaded_error"}}, "overloaded_error", "overloaded"),
        ({"error": "upstream gone"}, None, "upstream gone"),
        ({"error": {"code": "E42"}}, "E42", '{"code": "E42"}'),
    ],
    ids=["code", "type", "no-code", "no-message"],
)
async def test_provider_class_uses_the_platforms_own_code(tmp_path: Path, body: dict[str, Any], error_type: str | None, message: str) -> None:
    with serve(lambda _: Reply.json(body)) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url))
    assert (obs.status, obs.error_class, obs.error_type, obs.error_message) == ("error", "provider", error_type, message)
    assert obs.raw_response == body


async def test_an_error_inside_choices_is_a_provider_error(tmp_path: Path) -> None:
    body = chat_completion("", finish_reason="error")
    body["choices"][0]["error"] = {"message": "upstream disconnected", "code": 502}
    with serve(lambda _: Reply.json(body)) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url))
    assert (obs.error_class, obs.error_type, obs.error_message) == ("provider", "502", "upstream disconnected")
    assert obs.raw_response == body


REFUSALS = {
    "refusal-content-null": (_choice_body({"role": "assistant", "content": None, "refusal": REFUSAL}, "stop"), "refusal"),
    "refusal-content-missing": (_choice_body({"role": "assistant", "refusal": REFUSAL}, "stop"), "refusal"),
    "refusal-content-empty": (_choice_body({"role": "assistant", "content": "", "refusal": REFUSAL}, "stop"), "refusal"),
    "filter-with-refusal-text": (_choice_body({"role": "assistant", "refusal": REFUSAL}, "content_filter"), "content_filter"),
    "filter-no-text": (_choice_body({"role": "assistant", "content": None}, "content_filter"), "content_filter"),
    "filter-no-message": (_choice_body(None, "content_filter"), "content_filter"),
    "filter-partial-content": (_choice_body({"role": "assistant", "content": "Here is the start of"}, "content_filter"), "content_filter"),
}


@pytest.mark.parametrize("structured", [False, True], ids=["text", "output_schema"])
@pytest.mark.parametrize("case", sorted(REFUSALS))
async def test_refusal_class_names_the_signal_and_keeps_the_platforms_words(tmp_path: Path, case: str, structured: bool) -> None:
    body, signal = REFUSALS[case]
    with serve(lambda _: Reply.json(body)) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url), output_schema=SCHEMA if structured else None)
    assert (obs.status, obs.error_class, obs.error_type, obs.parsed_output) == ("error", "refusal", signal, None)
    assert f'finish_reason="{body["choices"][0]["finish_reason"]}"' in (obs.error_message or "")
    if "refusal" in (body["choices"][0].get("message") or {}):
        assert REFUSAL in (obs.error_message or "")
    assert obs.raw_response == body
    assert obs.usage == body["usage"]


@pytest.mark.parametrize(
    ("reply", "error_type"),
    [
        (Reply(status=200, body=b"<html>not json</html>"), "JSONDecodeError"),
        (Reply.json({"id": "x", "object": "chat.completion", "model": "m", "choices": []}), "ValueError"),
        (Reply.json(["not", "a", "completion"]), "TypeError"),
    ],
    ids=["html", "no-choices", "json-array"],
)
async def test_invalid_response_is_a_2xx_body_that_is_not_a_chat_completion(tmp_path: Path, reply: Reply, error_type: str) -> None:
    with serve(lambda _: reply) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url), output_schema=SCHEMA)
    assert (obs.status, obs.error_class, obs.error_type, obs.is_done) == ("error", "invalid_response", error_type, False)
    assert obs.raw_response is not None


INVALID_OUTPUTS = {
    "truncated-json": (chat_completion('{"label": "tru', finish_reason="length"), "JSONDecodeError", '"length"'),
    "not-json": (chat_completion("I think it is offensive"), "JSONDecodeError", '"stop"'),
    "schema-mismatch": (chat_completion('{"other": 1}'), "ValidationError", '"stop"'),
    "json-not-object": (chat_completion("[1, 2]"), "ValueError", '"stop"'),
    "no-text-unknown-finish-reason": (_choice_body({"role": "assistant", "content": None}, "SOME_NEW_REASON"), "ValueError", '"SOME_NEW_REASON"'),
}


@pytest.mark.parametrize("case", sorted(INVALID_OUTPUTS))
async def test_invalid_output_is_an_answer_that_fails_the_output_schema(tmp_path: Path, case: str) -> None:
    """The model answered, so the row is done; error_message shows the finish_reason as the platform sent it."""
    body, error_type, finish_reason = INVALID_OUTPUTS[case]
    with serve(lambda _: Reply.json(body)) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url), output_schema=SCHEMA)
    assert (obs.status, obs.error_class, obs.error_type, obs.is_done) == ("error", "invalid_output", error_type, True)
    assert f"finish_reason={finish_reason}" in (obs.error_message or ""), obs.error_message
    assert obs.raw_response == body
    assert obs.usage == body["usage"]


@pytest.mark.parametrize("case", ["truncated-json", "schema-mismatch"])
async def test_a_resume_does_not_re_ask_for_invalid_output_but_does_for_an_html_200(tmp_path: Path, case: str) -> None:
    unusable, _, _ = INVALID_OUTPUTS[case]
    records = [Record(record_id="answered", content="a"), Record(record_id="html", content="h")]

    def responder(req: Any) -> Reply:
        return Reply.json(unusable) if b'"a"' in req.body else Reply(status=200, body=b"<html>gateway</html>")

    with serve(responder) as srv:
        first = await buttermilk.collect(records=records, endpoints=[_ep(srv.base_url)], sink=tmp_path / "o.jsonl", output_schema=SCHEMA)
        again = await buttermilk.collect(records=records, endpoints=[_ep(srv.base_url)], sink=tmp_path / "o.jsonl", output_schema=SCHEMA)
        assert (sum(b'"a"' in r.body for r in srv.requests), sum(b'"h"' in r.body for r in srv.requests)) == (1, 2)
        fresh = await buttermilk.collect(
            records=records, endpoints=[_ep(srv.base_url)], sink=tmp_path / "o.jsonl", output_schema=SCHEMA, backfill=False
        )
        assert len(srv.requests) == 5  # --no-backfill collects the unusable answer again
    assert (first.invalid_output_count, first.error_count) == (1, 1)
    assert (again.skipped_backfill, again.invalid_output_count, again.error_count) == (1, 0, 1)
    assert (fresh.invalid_output_count, fresh.error_count) == (1, 1)
    assert [o.record_id for o in first.read_observations()] == ["answered"]


def test_cli_counts_invalid_output_without_exit_2_and_says_how_to_collect_it_again(tmp_path: Path) -> None:
    unusable, _, _ = INVALID_OUTPUTS["truncated-json"]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"record_id": "a", "content": "x"}\n', encoding="utf-8")
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps(SCHEMA), encoding="utf-8")
    with serve(lambda _: Reply.json(unusable)) as srv:
        cfg = tmp_path / "buttermilk.yaml"
        cfg.write_text(
            f"corpus: {corpus}\nsink: {tmp_path / 'o.jsonl'}\noutput_schema: {schema}\nparams: {{temperature: 0.0, max_tokens: 8}}\n"
            f"endpoints:\n  - {{id: m, model: vendor/m, base_url: '{srv.base_url}'}}\n",
            encoding="utf-8",
        )
        result = CliRunner().invoke(app, ["collect", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "invalid_output=1" in result.output
    assert "error=0" in result.output
    assert "max_tokens" in result.output
    assert "--no-backfill" in result.output


async def test_http_endpoint_failures_use_the_same_classes(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json({"error": {"message": "rate limited"}}, status=429)) as srv:

        async def calls_api(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
            response = await client.get(srv.base_url + "/search")
            response.raise_for_status()
            return response.json()

        async def broken(_: Record, __: httpx.AsyncClient) -> dict[str, object]:
            msg = "bug in user code"
            raise RuntimeError(msg)

        api = buttermilk.http_endpoint(calls_api, endpoint_id="api", endpoint_kind="rest", backoff=ONE_TRY)
        obs = await _one(tmp_path / "a", api)
        other = await _one(tmp_path / "b", buttermilk.http_endpoint(broken, endpoint_id="b", endpoint_kind="rest", backoff=ONE_TRY))
    assert (obs.error_class, obs.error_type, obs.http_status, obs.error_message) == ("http", "429", 429, "rate limited")
    assert obs.raw_response == {"error": {"message": "rate limited"}}
    assert (other.error_class, other.error_type, other.error_message) == ("other", "RuntimeError", "bug in user code")


async def test_a_resume_counts_refusals_as_done_and_retries_every_other_class(tmp_path: Path) -> None:
    refused, _ = REFUSALS["filter-with-refusal-text"]
    records = [Record(record_id="refused", content="r"), Record(record_id="failed", content="f")]

    def responder(req: Any) -> Reply:
        return Reply.json(refused) if b'"r"' in req.body else Reply.json({"error": "boom"}, status=400)

    with serve(responder) as srv:
        first = await buttermilk.collect(records=records, endpoints=[_ep(srv.base_url)], sink=tmp_path / "o.jsonl")
        again = await buttermilk.collect(records=records, endpoints=[_ep(srv.base_url)], sink=tmp_path / "o.jsonl")
        assert len(srv.requests) == 3  # the refused cell is not asked again
        fresh = await buttermilk.collect(records=records, endpoints=[_ep(srv.base_url)], sink=tmp_path / "o.jsonl", backfill=False)
        assert len(srv.requests) == 5  # --no-backfill still re-collects it
    assert (first.ok_count, first.refusal_count, first.error_count) == (0, 1, 1)
    assert (again.skipped_backfill, again.refusal_count, again.error_count) == (1, 0, 1)
    assert (fresh.refusal_count, fresh.error_count) == (1, 1)


def test_cli_does_not_exit_2_for_refusals_alone_and_counts_them(tmp_path: Path) -> None:
    refused, _ = REFUSALS["refusal-content-null"]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"record_id": "a", "content": "x"}\n', encoding="utf-8")
    with serve(lambda _: Reply.json(refused)) as srv:
        cfg = tmp_path / "buttermilk.yaml"
        cfg.write_text(
            f"corpus: {corpus}\nsink: {tmp_path / 'o.jsonl'}\nparams: {{temperature: 0.0, max_tokens: 8}}\n"
            f"endpoints:\n  - {{id: m, model: vendor/m, base_url: '{srv.base_url}'}}\n",
            encoding="utf-8",
        )
        result = CliRunner().invoke(app, ["collect", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "refusal=1" in result.output
    assert "error=0" in result.output


def test_rows_without_an_error_class_still_load_and_are_not_done() -> None:
    legacy = {
        "schema_version": "2.0.0",
        "observation_id": "o", "run_id": "r", "manifest_id": "m", "record_id": "a", "record_hash": "h",
        "record_hashes": [{"record_id": "a", "record_hash": "h"}], "endpoint_id": "m", "endpoint_kind": "llm",
        "model_alias": "m", "provider_model_id": "m", "repeat_idx": 0, "attempt": 1, "status": "error",
        "error_type": "ValueError", "error_message": "Assistant message content must be string or text block list",
        "latency_ms": 1, "observed_at": "2026-01-01T00:00:00Z",
    }  # fmt: skip
    obs = Observation.model_validate(legacy)
    assert (obs.error_class, obs.http_status, obs.response_headers) == (None, None, None)
    assert not obs.is_done
    # A truncated answer saved before invalid_output existed was invalid_response, and stays retried.
    assert not Observation.model_validate({**legacy, "error_class": "invalid_response", "error_type": "JSONDecodeError"}).is_done


SERVED = {"X-Request-Id": "req-123", "X-Served-Region": "eu-west", "Set-Cookie": "session=abc; HttpOnly"}


@pytest.mark.parametrize(
    "reply",
    [
        Reply.json(chat_completion("fine"), headers=SERVED),
        Reply.json({"error": {"message": "slow down"}}, status=429, headers=SERVED),
        Reply.json({"error": {"message": "Provider returned error", "code": 502}}, headers=SERVED),
        Reply(status=200, body=b"not json", headers=SERVED),
        Reply.json(REFUSALS["refusal-content-null"][0], headers=SERVED),
    ],
    ids=["ok", "http-error", "provider-error", "invalid-response", "refusal"],
)
async def test_response_headers_are_kept_verbatim_except_set_cookie(tmp_path: Path, reply: Reply) -> None:
    with serve(lambda _: reply) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url))
    headers = {k.lower(): v for k, v in (obs.response_headers or {}).items()}
    assert headers["x-request-id"] == "req-123"
    assert headers["x-served-region"] == "eu-west"
    assert "set-cookie" not in headers
    assert "content-length" in headers  # everything else the platform sent, unfiltered


async def test_no_response_means_no_headers(tmp_path: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    obs = await _one(tmp_path, _ep(f"http://127.0.0.1:{port}/v1"))
    assert obs.response_headers is None


async def test_http_endpoint_keeps_headers_of_an_error_response_only(tmp_path: Path) -> None:
    def responder(req: Any) -> Reply:
        status = 503 if req.path.endswith("fail") else 200
        return Reply.json({"error": "down"} if status == 503 else {"label": "x"}, status=status, headers=SERVED)

    with serve(responder) as srv:

        async def fetch(path: str, client: httpx.AsyncClient) -> dict[str, object]:
            response = await client.get(srv.base_url + path)
            response.raise_for_status()
            return response.json()

        async def fails(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
            return await fetch("/fail", client)

        async def works(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
            return await fetch("/ok", client)

        failed = await _one(tmp_path / "a", buttermilk.http_endpoint(fails, endpoint_kind="rest", backoff=ONE_TRY))
        ok = await _one(tmp_path / "b", buttermilk.http_endpoint(works, endpoint_kind="rest", backoff=ONE_TRY))
    assert {k.lower(): v for k, v in (failed.response_headers or {}).items()}["x-request-id"] == "req-123"
    assert ok.status == "ok"
    assert ok.response_headers is None  # the callable returns decoded data, not the response


async def test_saved_header_values_are_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that echoes our key in a response header must not put it in the dataset."""
    monkeypatch.setenv("BM_ECHO_KEY", "sk-ECHOED-SECRET-123")
    with serve(lambda req: Reply.json(chat_completion("fine"), headers={"X-Echo-Auth": req.headers["authorization"]})) as srv:
        ep = _ep(srv.base_url).model_copy(update={"api_key": "${BM_ECHO_KEY}"})
        obs = await _one(tmp_path, ep)
    echoed = {k.lower(): v for k, v in (obs.response_headers or {}).items()}["x-echo-auth"]
    assert "ECHOED-SECRET" not in echoed
    assert "ECHOED-SECRET" not in "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize("refusal", [True, {}, {"reason": "x"}, " ", "", None], ids=["true", "empty-object", "object", "blank", "empty", "null"])
async def test_only_a_non_blank_string_refusal_is_a_refusal(tmp_path: Path, refusal: object) -> None:
    body = chat_completion("fine", refusal=refusal)
    with serve(lambda _: Reply.json(body)) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url))
    assert obs.status == "ok", obs.error_message
    assert obs.raw_response == body


async def test_read_observations_returns_refusals_with_ok_rows(tmp_path: Path) -> None:
    """A refusal is data: read_observations() uses the same is_done definition as backfill."""
    refused, _ = REFUSALS["refusal-content-null"]
    records = [Record(record_id="refused", content="r"), Record(record_id="answered", content="a"), Record(record_id="failed", content="f")]

    def responder(req: Any) -> Reply:
        if b'"r"' in req.body:
            return Reply.json(refused)
        if b'"a"' in req.body:
            return Reply.json(chat_completion("fine"))
        return Reply.json({"error": "bad"}, status=400)

    with serve(responder) as srv:
        res = await buttermilk.collect(records=records, endpoints=[_ep(srv.base_url)], sink=tmp_path / "o.jsonl")
    for rows in (res.read_observations(), res.read_observations(all_existing=True)):
        assert sorted(o.record_id for o in rows) == ["answered", "refused"]


def test_observations_and_manifests_are_schema_2_1_0_or_later() -> None:
    assert tuple(int(p) for p in SCHEMA_VERSION.split(".")) >= (2, 1, 0)


@pytest.mark.parametrize("structured", [False, True], ids=["text", "output_schema"])
@pytest.mark.parametrize("content", ['{"label": "x"}', None], ids=["with-content", "no-content"])
async def test_finish_reason_error_is_a_provider_error_and_retried(tmp_path: Path, structured: bool, content: str | None) -> None:
    """finish_reason "error" is the platform saying generation failed: not an answer, whatever the content."""
    body = chat_completion(content, finish_reason="error")
    with serve(lambda _: Reply.json(body)) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url), output_schema=SCHEMA if structured else None)
        again = await buttermilk.collect(
            records=[Record(record_id="a", content="x")],
            endpoints=[_ep(srv.base_url)],
            sink=tmp_path / "o.jsonl",
            output_schema=SCHEMA if structured else None,
        )
        assert (len(srv.requests), again.skipped_backfill) == (2, 0)  # retried on resume
    assert (obs.status, obs.error_class, obs.is_done) == ("error", "provider", False)
    assert 'finish_reason="error"' in (obs.error_message or "")
    assert obs.raw_response == body


@pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry-run"])
async def test_a_broken_output_schema_fails_at_setup_before_any_call(tmp_path: Path, dry_run: bool) -> None:
    with serve(lambda _: Reply.json(chat_completion('{"label": "x"}'))) as srv:
        with pytest.raises(jsonschema.SchemaError, match="nonsense"):
            await buttermilk.collect(
                records=[Record(record_id="a", content="x")],
                endpoints=[_ep(srv.base_url)],
                sink=tmp_path / "o.jsonl",
                output_schema={"type": "nonsense"},
                dry_run=dry_run,
            )
        assert srv.requests == []
    assert not list(tmp_path.glob("o*.jsonl"))


async def test_a_schema_that_cannot_be_applied_is_not_counted_as_the_models_answer(tmp_path: Path) -> None:
    """Only a missing, undecodable or schema-failing answer is invalid_output; a schema problem is not an answer."""
    unresolvable = {"$ref": "urn:missing"}  # passes check_schema, fails when applied
    with serve(lambda _: Reply.json(chat_completion('{"label": "x"}'))) as srv:
        obs = await _one(tmp_path, _ep(srv.base_url), output_schema=unresolvable)
    assert (obs.status, obs.error_class, obs.is_done) == ("error", "other", False)


@pytest.mark.parametrize(("old", "named"), [("max_delay_s", "max_wait_s"), ("timeout_s", "read_timeout_s")])
def test_a_removed_backoff_setting_names_its_replacement(old: str, named: str) -> None:
    with pytest.raises(ValueError, match=named):
        BackoffConfig.model_validate({old: 30})
