# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate 2 unit tests for buttermilk.sink."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from buttermilk.schemas import (
    ExecutionEnvMetadata,
    Observation,
    ObservationRecordRef,
    ResolvedEndpoint,
    RunManifest,
)
from buttermilk.sink import ObservationSink

pytestmark = pytest.mark.anyio


def _obs(
    obs_id: str,
    run_id: str,
    record_id: str,
    *,
    request_hash: str | None = "h" * 64,
    status: str = "ok",
) -> Observation:
    return Observation(
        observation_id=obs_id,
        run_id=run_id,
        manifest_id="man_1",
        record_id=record_id,
        record_hash="r" * 64,
        record_hashes=[ObservationRecordRef(record_id=record_id, record_hash="r" * 64)],
        endpoint_id="ep1",
        endpoint_kind="llm" if request_hash else "cots",
        model_alias="ep1",
        provider_model_id="ep1",
        request_hash=request_hash,
        repeat_idx=0,
        attempt=1,
        status=status,  # type: ignore[arg-type]
        raw_response={"val": obs_id},
        error_type="HTTPStatusError" if status == "error" else None,
        error_message="err" if status == "error" else None,
        latency_ms=5,
        observed_at=datetime.now(tz=UTC),
    )


async def test_sink_append_only_gzip_and_null_safe_backfill_keys(tmp_path: Path) -> None:
    sink_uri = tmp_path / "observations" / "sweep.jsonl.gz"
    sink = ObservationSink(sink_uri)

    manifest = RunManifest(
        manifest_id="man_1",
        run_id="run_1",
        created_at=datetime.now(tz=UTC),
        buttermilk_version="2.0.0",
        study_git_sha="abc",
        uv_lock_hash="def",
        endpoints={
            "ep1": ResolvedEndpoint(
                endpoint_kind="cots",
                adapter="http_endpoint",
                base_url=None,
                model_or_path="ep1",
                config_hash="0" * 64,
            )
        },
        execution_env=ExecutionEnvMetadata(
            runner_type="local",
            concurrency=1,
            backoff={"initial_delay_s": 1.0, "max_delay_s": 10.0, "max_attempts": 2},
            python_version="3.11.2",
            os_platform="Linux",
        ),
    )
    m_uri = await sink.write_manifest(manifest)
    assert Path(m_uri).exists()

    p1 = await sink.write_observations(
        [
            _obs("o1", "run_1", "rec1", request_hash=None, status="ok"),
            _obs("o2", "run_1", "rec2", request_hash=None, status="error"),
        ],
        run_id="run_1",
    )
    sha_before = hashlib.sha256(Path(p1).read_bytes()).hexdigest()

    keys = await sink.existing_keys()
    assert keys == {("rec1", "r" * 64, "ep1", "", "ep1", 0)}

    # Backfill appends new part file without modifying existing file
    p2 = await sink.write_observations([_obs("o3", "run_2", "rec2", request_hash=None, status="ok")], run_id="run_2")
    assert p1 != p2
    assert hashlib.sha256(Path(p1).read_bytes()).hexdigest() == sha_before

    all_ok = await sink.read_observations(status="ok")
    assert [o.record_id for o in all_ok] == ["rec1", "rec2"]


async def test_sink_rejects_incompatible_major_schema_version(tmp_path: Path) -> None:
    sink = ObservationSink(tmp_path / "obs_dir")
    bad_file = tmp_path / "obs_dir" / "observations" / "run_id=bad" / "part-0000.jsonl"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    row = _obs("o1", "bad", "rec1").model_dump(mode="json")
    row["schema_version"] = "3.0.0"

    bad_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible schema_version major 3"):
        await sink.read_observations()
