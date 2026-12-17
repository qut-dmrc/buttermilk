# SPDX-License-Identifier: GPL-3.0-or-later
"""[dlt] extra: buttermilk has no dlt code; this checks the documented recipe (load sink JSONL with raw_response as JSON) works."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

dlt = pytest.importorskip("dlt")
duckdb = pytest.importorskip("duckdb")

import buttermilk  # noqa: E402
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record  # noqa: E402
from tests.wire_server import Reply, chat_completion, serve  # noqa: E402

pytestmark = [pytest.mark.extras, pytest.mark.anyio]


async def test_observations_load_into_duckdb_with_raw_response_kept_as_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt_data"))
    monkeypatch.setenv("RUNTIME__DLTHUB_TELEMETRY", "false")
    sink = tmp_path / "obs.jsonl.gz"
    body = chat_completion('{"label": "a"}')
    body["choices"][0]["message"]["annotations"] = [{"type": "x", "nested": {"deep": [1, 2]}}]
    ep = LLMEndpoint(
        id="model_alias",
        model="vendor/model_alias",
        base_url="http://placeholder",
        params=GenerationParams(temperature=0.0, max_tokens=8),
        backoff=BackoffConfig(initial_delay_s=0.001, max_delay_s=0.002, max_attempts=1),
    )
    with serve(lambda req: Reply.json(body) if b"r3" not in req.body else Reply.json({"error": "x"}, status=400)) as srv:
        res = await buttermilk.collect(
            records=[Record(record_id=f"r{i}", content=f"r{i}") for i in range(4)],
            endpoints=[ep.model_copy(update={"base_url": srv.base_url})],
            sink=sink,
            prompts=["{{ record_id }}"],
        )
    assert (res.ok_count, res.error_count) == (3, 1)

    @dlt.resource(
        name="observations",
        write_disposition="append",
        columns={"raw_response": {"data_type": "json"}, "parsed_output": {"data_type": "json"}, "usage": {"data_type": "json"}},
    )
    def observations() -> Iterator[dict[str, Any]]:
        for obs in buttermilk.ObservationSink(sink).read_observations_sync():
            yield obs.model_dump(mode="json")

    db_path = tmp_path / "obs.duckdb"
    pipeline = dlt.pipeline(
        pipeline_name="bm_obs", destination=dlt.destinations.duckdb(str(db_path)), dataset_name="study", pipelines_dir=str(tmp_path / "pipelines")
    )
    info = pipeline.run(observations())
    assert not info.has_failed_jobs

    con = duckdb.connect(str(db_path))
    tables = {row[0] for row in con.execute("select table_name from information_schema.tables where table_schema = 'study'").fetchall()}
    assert "observations" in tables
    assert not any(t.startswith("observations__raw_response") for t in tables), "raw_response was normalised into child tables"
    col_type = con.execute(
        "select data_type from information_schema.columns where table_schema='study' and table_name='observations' and column_name='raw_response'"
    ).fetchone()
    assert col_type is not None
    assert col_type[0] == "JSON"
    rows = con.execute("select record_id, status, raw_response from study.observations order by record_id").fetchall()
    assert [r[0] for r in rows] == ["r0", "r1", "r2", "r3"]
    ok_raw = {r[0]: json.loads(r[2]) for r in rows if r[1] == "ok"}
    assert ok_raw["r0"] == body
    assert json.loads(rows[3][2]) == {"error": "x"}
