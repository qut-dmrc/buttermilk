# SPDX-License-Identifier: GPL-3.0-or-later
"""Secrets resolved from ${ENV_VAR} must never reach observations, manifests, logs, exceptions, or spans."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record
from tests.wire_server import Reply, WireRequest, chat_completion, serve

pytestmark = pytest.mark.anyio

LLM_SECRET = "sk-llm-SECRET-4f9c1d"
COTS_SECRET = "cots-SECRET-77ab02"
_EXPORTER = InMemorySpanExporter()


@pytest.fixture(scope="module")
def spans() -> InMemorySpanExporter:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
    trace.set_tracer_provider(provider)
    return _EXPORTER


def _responder(req: WireRequest) -> Reply:
    if req.path.startswith("/cots"):
        if req.body.endswith(b'"r2"}'):
            return Reply.json({"error": "unauthorised"}, status=401)
        return Reply.json({"score": 0.5})
    rid = req.json()["messages"][-1]["content"]
    if rid == "r1":
        return Reply.json({"error": {"message": "bad key"}}, status=401)
    if rid == "r2":
        return Reply(mode="reset")
    return Reply.json(chat_completion("ok"))


async def test_secrets_absent_from_every_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], spans: InMemorySpanExporter, isolated_home: Path
) -> None:
    monkeypatch.setenv("BM_LLM_KEY", LLM_SECRET)
    monkeypatch.setenv("BM_COTS_KEY", COTS_SECRET)
    sink = tmp_path / "study" / "obs.jsonl"
    with serve(_responder) as srv:
        llm = LLMEndpoint(
            id="model_alias",
            model="vendor/model_alias",
            base_url=srv.base_url,
            api_key="${BM_LLM_KEY}",
            headers={"X-Extra": "${BM_LLM_KEY}"},
            params=GenerationParams(temperature=0.0, max_tokens=8),
            backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=2),
        )
        base = srv.base_url

        async def cots(rec: Record, client: httpx.AsyncClient) -> dict[str, object]:
            return (await client.post(f"{base}/cots", json={"id": rec.record_id})).raise_for_status().json()

        cots_ep = buttermilk.http_endpoint(cots, endpoint_kind="cots", headers={"Authorization": "Bearer ${BM_COTS_KEY}"})
        records = [Record(record_id=f"r{i}", content=f"r{i}") for i in range(4)]
        res_llm = await buttermilk.collect(records=records, endpoints=[llm], sink=sink, prompts=["{{ record_id }}"])
        res_cots = await buttermilk.collect(records=records, endpoints=[cots_ep], sink=sink)
        auth = {r.headers.get("authorization") for r in srv.requests}
    # The secrets were really used on the wire...
    assert f"Bearer {LLM_SECRET}" in auth
    assert f"Bearer {COTS_SECRET}" in auth
    assert res_llm.error_count == 2
    assert res_cots.error_count == 1

    # ...and appear nowhere we persist or emit.
    persisted = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "study").rglob("*") if p.is_file())
    out, err = capfd.readouterr()
    span_dump = "".join(s.to_json() for s in spans.get_finished_spans())
    assert spans.get_finished_spans(), "expected observation spans to be recorded"
    errors = "".join(f"{o.error_type}{o.error_message}" for o in res_llm.read_observations(all_existing=True))
    for secret in (LLM_SECRET, COTS_SECRET):
        for name, blob in {"sink files": persisted, "stdout": out, "stderr logs": err, "spans": span_dump, "errors": errors}.items():
            assert secret not in blob, f"secret leaked into {name}"
        assert secret not in res_llm.manifest.model_dump_json() + res_cots.manifest.model_dump_json()
        assert secret not in repr(res_llm) + repr(res_cots)
    assert res_llm.manifest.endpoints["model_alias"].operational_policy["header_keys"] == ["X-Extra"]
    assert not (isolated_home / ".cache").exists()


async def test_missing_secret_error_names_the_variable_not_a_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BM_OTHER", LLM_SECRET)
    monkeypatch.delenv("BM_ABSENT", raising=False)
    ep = LLMEndpoint(id="a", model="m", base_url="http://127.0.0.1:9", api_key="${BM_ABSENT}", params=GenerationParams(temperature=0, max_tokens=1))
    with pytest.raises(ValueError, match="BM_ABSENT") as info:
        await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    assert LLM_SECRET not in str(info.value)
    assert not list(tmp_path.iterdir())


def _ep(base_url: str, **kwargs: object) -> LLMEndpoint:
    return LLMEndpoint(
        id="model_alias",
        model="vendor/model_alias",
        base_url=base_url,
        params=GenerationParams(temperature=0.0, max_tokens=8),
        backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1),
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("bad", ["sk-SECRET-KEY-123\r", "sk-SECRET-KEY-123\n", " sk-SECRET-KEY-123", "sk-SECRET-KEY-123 ", "sk-SECRET\tKEY-123"])
@pytest.mark.parametrize("where", ["api_key", "header"])
async def test_secret_with_control_characters_or_padding_fails_at_setup_without_echoing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], bad: str, where: str
) -> None:
    """A CRLF .env file must not turn into an httpx header error that quotes the Authorization value."""
    monkeypatch.setenv("MY_API_KEY", bad)
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        ep = _ep(srv.base_url, api_key="${MY_API_KEY}") if where == "api_key" else _ep(srv.base_url, headers={"X-Key": "${MY_API_KEY}"})
        for dry_run in (True, False):
            with pytest.raises(ValueError, match="MY_API_KEY") as info:
                await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl", dry_run=dry_run)
            assert "SECRET" not in str(info.value)
        assert srv.requests == []
    assert "SECRET" not in "".join(capfd.readouterr())
    assert not list(tmp_path.iterdir())


async def test_secret_in_base_url_stays_out_of_manifest_errors_logs_and_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], spans: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("GW_TOKEN", "SECRET-PATH-TOKEN")
    monkeypatch.setenv("MY_API_KEY", "sk-SECRET-KEY-123")
    spans.clear()
    sink = tmp_path / "study" / "obs.jsonl"
    with serve(lambda _: Reply.json({"error": "nope"}, status=401)) as srv:
        ep = _ep(srv.base_url + "/${GW_TOKEN}/v1", api_key="${MY_API_KEY}")
        res = await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=sink)
        assert srv.requests[0].path == "/SECRET-PATH-TOKEN/v1/chat/completions"
    obs = buttermilk.ObservationSink(sink).read_observations_sync()
    assert res.error_count == 1
    assert obs[0].error_message is not None
    assert "${GW_TOKEN}" in obs[0].error_message, obs[0].error_message  # the URL is still recognisable
    assert res.manifest.endpoints["model_alias"].base_url == srv.base_url + "/${GW_TOKEN}/v1"
    persisted = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "study").rglob("*") if p.is_file())
    span_dump = "".join(s.to_json() for s in spans.get_finished_spans())
    for name, blob in {"sink": persisted, "logs": "".join(capfd.readouterr()), "spans": span_dump, "result": repr(res)}.items():
        assert "SECRET" not in blob, f"secret leaked into {name}"


async def test_raw_response_is_kept_verbatim_even_when_the_server_echoes_a_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """raw_response is the untouched wire body by design; only buttermilk's own text (error_message) is redacted."""
    monkeypatch.setenv("GW_TOKEN", "SECRET-PATH-TOKEN")
    with serve(lambda req: Reply.json({"error": {"message": f"bad path {req.path}"}}, status=404)) as srv:
        await buttermilk.collect(
            records=[Record(record_id="a", content="x")], endpoints=[_ep(srv.base_url + "/${GW_TOKEN}/v1")], sink=tmp_path / "o.jsonl"
        )
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert obs.raw_response == {"error": {"message": "bad path /SECRET-PATH-TOKEN/v1/chat/completions"}}
    assert "SECRET" not in (obs.error_message or "")


async def test_rotating_a_token_in_base_url_or_header_does_not_block_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sink = tmp_path / "o.jsonl"
    records = [Record(record_id=f"r{i}", content="x") for i in range(3)]
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        ep = _ep(srv.base_url + "/${GW_TOKEN}/v1", headers={"X-Key": "${HDR_TOKEN}"})
        monkeypatch.setenv("GW_TOKEN", "tok-AAAA")
        monkeypatch.setenv("HDR_TOKEN", "hdr-AAAA")
        first = await buttermilk.collect(records=records, endpoints=[ep], sink=sink)
        monkeypatch.setenv("GW_TOKEN", "tok-BBBB")
        monkeypatch.setenv("HDR_TOKEN", "hdr-BBBB")
        again = await buttermilk.collect(records=records, endpoints=[ep], sink=sink, dry_run=True)
    assert first.ok_count == 3
    assert again.pending_count == 0
    assert again.manifest.endpoints["model_alias"].config_hash == first.manifest.endpoints["model_alias"].config_hash


async def test_redacts_resolved_values_from_http_endpoint_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BM_COTS_KEY", COTS_SECRET)

    async def leaky(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
        msg = f"upstream rejected {client.headers['Authorization']}"
        raise RuntimeError(msg)

    ep = buttermilk.http_endpoint(leaky, endpoint_kind="cots", headers={"Authorization": "Bearer ${BM_COTS_KEY}"})
    res = await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert res.error_count == 1
    assert obs.error_message == "upstream rejected Bearer ${BM_COTS_KEY}"


async def test_percent_encoded_forms_of_resolved_values_are_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """httpx quotes the URL it sent, so a value with characters such as '"' or '<' appears percent-encoded in its error text."""
    monkeypatch.setenv("GW_KEY", 'SECRET"key<tail>')
    with serve(lambda _: Reply.json({"error": "no"}, status=401)) as srv:
        ep = _ep(srv.base_url + "/v1?key=${GW_KEY}")
        await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
        assert "SECRET" in srv.requests[0].path  # the value really was sent, encoded
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert "SECRET" not in (obs.error_message or ""), obs.error_message
    assert "${GW_KEY}" in (obs.error_message or "")


async def test_short_non_credential_values_do_not_garble_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BM_SHARD", "1")
    with serve(lambda _: Reply.json({"error": "no"}, status=401)) as srv:
        ep = _ep(srv.base_url + "/${BM_SHARD}/v1", headers={"X-Shard": "${BM_SHARD}"})
        await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert "401 Unauthorized" in (obs.error_message or ""), obs.error_message


@pytest.mark.parametrize("header", ["Authorization", "X-Api-Key", "x-goog-api-key", "X-Auth-Token"])
async def test_short_credentials_are_always_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str) -> None:
    monkeypatch.setenv("BM_SHORT_KEY", "k9")
    template = "Bearer ${BM_SHORT_KEY}" if header == "Authorization" else "${BM_SHORT_KEY}"

    async def leaky(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
        msg = f"upstream rejected credential <{client.headers[header]}>"
        raise RuntimeError(msg)

    ep = buttermilk.http_endpoint(leaky, endpoint_kind="cots", headers={header: template})
    await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert "k9" not in (obs.error_message or ""), obs.error_message


async def test_short_api_key_is_always_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BM_SHORT_KEY", "k9")
    with serve(lambda _: Reply.json({"error": "no"}, status=401)) as srv:
        ep = _ep(srv.base_url + "/k9/v1", api_key="${BM_SHORT_KEY}")  # the key also happens to appear in the URL text
        await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert "k9" not in (obs.error_message or ""), obs.error_message


@pytest.mark.parametrize(
    ("var", "where"),
    [("GW_KEY", "query"), ("ACCESS_CODE", "path"), ("DB_PASS", "query"), ("SVC_TOKEN", "path")],
)
async def test_short_credentials_named_by_their_variable_are_always_redacted_in_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, var: str, where: str
) -> None:
    """A credential under 8 characters in base_url is recognised by its ${VAR} name, not only by a header name."""
    monkeypatch.setenv(var, "q7z")
    with serve(lambda _: Reply.json({"error": "no"}, status=401)) as srv:
        url = srv.base_url + (f"/v1?key=${{{var}}}" if where == "query" else f"/${{{var}}}/v1")
        await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[_ep(url)], sink=tmp_path / "o.jsonl")
        assert "q7z" in srv.requests[0].path  # the value really was sent
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert "q7z" not in (obs.error_message or ""), obs.error_message
    assert f"${{{var}}}" in (obs.error_message or "")


@pytest.mark.parametrize("var", ["DB_PASS", "ACCESS_ID", "SVC_SECRET"])
async def test_short_credentials_named_by_their_variable_are_always_redacted_in_other_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, var: str
) -> None:
    monkeypatch.setenv(var, "q7z")

    async def leaky(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
        msg = f"upstream rejected <{client.headers['X-Route']}>"
        raise RuntimeError(msg)

    ep = buttermilk.http_endpoint(leaky, endpoint_kind="cots", headers={"X-Route": f"${{{var}}}"})
    await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert "q7z" not in (obs.error_message or ""), obs.error_message


@pytest.mark.parametrize("header", ["X-Access-Id", "X-Db-Pass"])
async def test_access_and_pass_headers_are_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: str) -> None:
    monkeypatch.setenv("BM_SHORT", "q7z")

    async def leaky(_: Record, client: httpx.AsyncClient) -> dict[str, object]:
        msg = f"upstream rejected <{client.headers[header]}>"
        raise RuntimeError(msg)

    ep = buttermilk.http_endpoint(leaky, endpoint_kind="cots", headers={header: "${BM_SHORT}"})
    await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[ep], sink=tmp_path / "o.jsonl")
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    assert "q7z" not in (obs.error_message or ""), obs.error_message


@pytest.mark.parametrize("param", ["key", "api_key", "access_token", "sig"])
async def test_short_values_of_credential_named_query_parameters_are_always_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, param: str
) -> None:
    monkeypatch.setenv("BM_VAL", "q7z")
    with serve(lambda _: Reply.json({"error": "no"}, status=401)) as srv:
        url = srv.base_url + f"/v1?region=eu&{param}=${{BM_VAL}}"
        await buttermilk.collect(records=[Record(record_id="a", content="x")], endpoints=[_ep(url)], sink=tmp_path / "o.jsonl")
        assert "q7z" in srv.requests[0].path
    (obs,) = buttermilk.ObservationSink(tmp_path / "o.jsonl").read_observations_sync()
    message = obs.error_message or ""
    if param == "sig":  # not a credential name: a short value is left alone so it does not garble the message
        assert "q7z" in message, message
    else:
        assert "q7z" not in message, message
        assert "${BM_VAL}" in message
