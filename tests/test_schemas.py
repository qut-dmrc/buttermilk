# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate 1 unit tests for buttermilk.schemas."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from buttermilk.schemas import (
    SCHEMA_VERSION,
    ContentPart,
    ExecutionEnvMetadata,
    Observation,
    ObservationRecordRef,
    ProvenanceSnapshot,
    Record,
    ResolvedEndpoint,
    RunManifest,
    assert_no_reference_fields,
    compute_request_hash,
    strip_reference_fields,
)


def _sample_record() -> Record:
    return Record(record_id="rec_001", content="Parliamentary speech sample", metadata={"speaker": "A"})


def test_record_auto_derives_hashes_and_part_hashes() -> None:
    rec = _sample_record()
    assert rec.reference_excluded is True
    assert len(rec.record_hash) == 64
    assert len(rec.part_hashes) == 1
    assert rec.part_hashes[0].part_id == "content"
    assert rec.part_hashes[0].content_type == "text"
    assert len(rec.part_hashes[0].sha256) == 64


def test_record_multimodal_part_hashes_and_forbids_reference_excluded_false() -> None:
    rec = Record(
        record_id="rec_mm",
        content=[
            ContentPart(type="text", text="Exhibit A"),
            ContentPart(type="image_ref", uri="s3://bucket/img.png", mime_type="image/png"),
        ],
    )
    assert len(rec.part_hashes) == 2
    assert [p.content_type for p in rec.part_hashes] == ["text", "image_ref"]

    with pytest.raises(ValidationError):
        Record(record_id="bad", content="x", reference_excluded=False)


def test_strip_reference_fields_and_leak_guard() -> None:
    raw = {
        "record_id": "rec_2",
        "content": "Post text",
        "ground_truth": "violation",
        "nested": {"author_bio": "secret", "region": "AU"},
        "speaker": "MP1",
    }
    stripped = strip_reference_fields(raw, reference_fields=["ground_truth", "author_bio"])
    assert "ground_truth" not in stripped.metadata
    assert "author_bio" not in stripped.metadata["nested"]
    assert stripped.metadata["speaker"] == "MP1"
    assert stripped.metadata["nested"]["region"] == "AU"
    assert_no_reference_fields(stripped, ["ground_truth", "author_bio"])

    leaking = Record(record_id="leak", content="x", metadata={"nested": {"ground_truth": "yes"}})
    with pytest.raises(ValueError, match="ground_truth"):
        assert_no_reference_fields(leaking, ["ground_truth"])


def test_strip_reference_fields_respects_metadata_fields_allowlist() -> None:
    raw = {
        "record_id": "rec_3",
        "content": "Movie seed",
        "tmdb_id": 12345,
        "secret_notes": "do not include",
        "ground_truth": "drop",
    }
    rec = strip_reference_fields(raw, reference_fields=["ground_truth"], metadata_fields=["tmdb_id", "ground_truth"])
    assert rec.metadata == {"tmdb_id": 12345}


def test_observation_cross_consistency_backfill_and_semver() -> None:
    rec = _sample_record()
    req_hash = compute_request_hash("sys", "prompt", "clarity", {"type": "object"})
    assert len(req_hash) == 64

    obs = Observation(
        observation_id="obs_1",
        run_id="run_1",
        manifest_id="man_1",
        record_id=rec.record_id,
        record_hash=rec.record_hash,
        record_hashes=[ObservationRecordRef(record_id=rec.record_id, record_hash=rec.record_hash)],
        endpoint_id="flagship",
        endpoint_kind="llm",
        model_alias="flagship",
        provider_model_id="anthropic/claude-sonnet-4",
        prompt_id="prompts/judge.j2",
        criterion="clarity",
        request_hash=req_hash,
        repeat_idx=0,
        attempt=1,
        status="ok",
        raw_response={"id": "resp_1", "choices": []},
        latency_ms=42,
        observed_at=datetime.now(tz=UTC),
    )
    assert obs.backfill_key == (rec.record_id, rec.record_hash, "flagship", req_hash, "flagship", 0)

    cots_obs = Observation(
        observation_id="obs_2",
        run_id="run_1",
        manifest_id="man_1",
        record_id=rec.record_id,
        record_hash=rec.record_hash,
        record_hashes=[ObservationRecordRef(record_id=rec.record_id, record_hash=rec.record_hash)],
        endpoint_id="perspective",
        endpoint_kind="cots",
        model_alias="perspective",
        provider_model_id="perspective",
        repeat_idx=0,
        attempt=1,
        status="error",
        raw_response={"error": {"code": 429}},
        error_type="HTTPStatusError",
        error_message="429 Too Many Requests",
        latency_ms=10,
        observed_at=datetime.now(tz=UTC),
    )
    assert cots_obs.backfill_key == (rec.record_id, rec.record_hash, "perspective", "", "perspective", 0)

    with pytest.raises(ValidationError):
        Observation(
            observation_id="bad_ok",
            run_id="r",
            manifest_id="m",
            record_id="rec",
            record_hash=rec.record_hash,
            record_hashes=[ObservationRecordRef(record_id="rec", record_hash=rec.record_hash)],
            endpoint_id="e",
            endpoint_kind="llm",
            model_alias="e",
            provider_model_id="m",
            repeat_idx=0,
            attempt=1,
            status="ok",
            raw_response=None,
            latency_ms=1,
            observed_at=datetime.now(tz=UTC),
        )

    with pytest.raises(ValidationError):
        Observation(
            observation_id="bad_err",
            run_id="r",
            manifest_id="m",
            record_id="rec",
            record_hash=rec.record_hash,
            record_hashes=[ObservationRecordRef(record_id="rec", record_hash=rec.record_hash)],
            endpoint_id="e",
            endpoint_kind="llm",
            model_alias="e",
            provider_model_id="m",
            repeat_idx=0,
            attempt=1,
            status="error",
            error_type=None,
            error_message=None,
            latency_ms=1,
            observed_at=datetime.now(tz=UTC),
        )

    with pytest.raises(ValidationError):
        Observation(
            observation_id="bad_ver",
            schema_version="3.0.0",
            run_id="r",
            manifest_id="m",
            record_id="rec",
            record_hash=rec.record_hash,
            record_hashes=[ObservationRecordRef(record_id="rec", record_hash=rec.record_hash)],
            endpoint_id="e",
            endpoint_kind="llm",
            model_alias="e",
            provider_model_id="m",
            repeat_idx=0,
            attempt=1,
            status="ok",
            raw_response={"ok": True},
            latency_ms=1,
            observed_at=datetime.now(tz=UTC),
        )

    with pytest.raises(ValidationError):
        Observation(
            observation_id="bad_cots",
            run_id="r",
            manifest_id="m",
            record_id="rec",
            record_hash=rec.record_hash,
            record_hashes=[ObservationRecordRef(record_id="rec", record_hash=rec.record_hash)],
            endpoint_id="e",
            endpoint_kind="cots",
            model_alias="e",
            provider_model_id="e",
            request_hash="abc",
            repeat_idx=0,
            attempt=1,
            status="ok",
            raw_response={"score": 0.1},
            latency_ms=1,
            observed_at=datetime.now(tz=UTC),
        )


def test_run_manifest_is_immutable() -> None:
    manifest = RunManifest(
        schema_version=SCHEMA_VERSION,
        manifest_id="man_1",
        run_id="run_1",
        created_at=datetime.now(tz=UTC),
        buttermilk_version="2.0.0",
        study_git_sha="deadbeef",
        uv_lock_hash="cafebabe",
        endpoints={
            "rest_ep": ResolvedEndpoint(
                endpoint_kind="rest",
                adapter="http_endpoint",
                base_url=None,
                model_or_path="rest_ep",
                config_hash="0" * 64,
            )
        },
        request_provenance={"h1": ProvenanceSnapshot(prompt_id="p.j2", criterion="clarity")},
        execution_env=ExecutionEnvMetadata(
            runner_type="local",
            concurrency=4,
            backoff={"initial_delay_s": 1.0, "max_delay_s": 60.0, "max_attempts": 5},
            python_version="3.11.2",
            os_platform="Linux",
        ),
    )
    assert manifest.endpoints["rest_ep"].base_url is None
    with pytest.raises(ValidationError):
        manifest.run_id = "mutated"  # type: ignore[misc]
