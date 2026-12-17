# SPDX-License-Identifier: GPL-3.0-or-later
"""[otel] extra: spans reach a local OTLP/HTTP receiver at the standard path, carry run context, and no secrets."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from tests.wire_server import Reply, WireRequest, chat_completion, serve

pytestmark = pytest.mark.extras
REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET = "sk-otel-SECRET-31d8"

_RUN = """
import sys, anyio, buttermilk
from buttermilk import LLMEndpoint, GenerationParams, BackoffConfig, Record
ep = LLMEndpoint(id="model_alias", model="vendor/model_alias", base_url=sys.argv[1], api_key="${BM_OTEL_KEY}",
                 params=GenerationParams(temperature=0.0, max_tokens=4), backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1))
recs = [Record(record_id=f"r{i}", content="x") for i in range(3)]
res = anyio.run(lambda: buttermilk.collect(records=recs, endpoints=[ep], sink=sys.argv[2]))
print(res.manifest.run_id)
"""


def _otlp_receiver(received: list[WireRequest]) -> object:
    def responder(req: WireRequest) -> Reply:
        received.append(req)
        return Reply(status=200, body=b"", headers={"Content-Type": "application/x-protobuf"})

    return responder


def test_spans_are_exported_to_otlp_endpoint_from_env(tmp_path: Path) -> None:
    received: list[WireRequest] = []
    with serve(lambda _: Reply.json(chat_completion("ok"))) as llm, serve(_otlp_receiver(received)) as collector:  # type: ignore[arg-type]
        env = {**os.environ, "OTEL_EXPORTER_OTLP_ENDPOINT": collector.base_url, "BM_OTEL_KEY": SECRET}
        env.pop("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", None)
        proc = subprocess.run(
            [sys.executable, "-c", _RUN, llm.base_url, str(tmp_path / "obs.jsonl")],
            env=env,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    assert proc.returncode == 0, proc.stderr
    run_id = proc.stdout.strip().splitlines()[-1]
    assert received, "no OTLP export reached the receiver (spans were not flushed before exit)"
    assert {r.path for r in received} == {"/v1/traces"}, "OTLP/HTTP traces must be POSTed to <endpoint>/v1/traces"
    spans = []
    for req in received:
        msg = ExportTraceServiceRequest()
        msg.ParseFromString(req.body)
        spans += [span for rs in msg.resource_spans for ss in rs.scope_spans for span in ss.spans]
        assert SECRET.encode() not in req.body
    calls = [s for s in spans if s.name == "buttermilk.observation.call"]
    assert len(calls) == 3
    attrs = [{a.key: a.value.string_value for a in s.attributes} for s in calls]
    assert {a["record_id"] for a in attrs} == {"r0", "r1", "r2"}
    assert {a["run_id"] for a in attrs} == {run_id}
