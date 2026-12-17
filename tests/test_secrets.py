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
