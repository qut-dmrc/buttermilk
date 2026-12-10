# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate 2 unit tests for buttermilk.telemetry."""

from __future__ import annotations

import json

import pytest

from buttermilk.telemetry import configure_otel_if_enabled, get_logger, get_tracer, record_span


def test_structlog_emits_json_and_otel_span_works(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert configure_otel_if_enabled() is False

    logger = get_logger(run_id="run_1", endpoint="flagship")
    logger.info("observation_completed", record_id="r1", record_hashes=["abc123"])
    out = capsys.readouterr().out.strip().splitlines()[-1]
    parsed = json.loads(out)
    assert parsed["event"] == "observation_completed"
    assert parsed["run_id"] == "run_1"
    assert parsed["endpoint"] == "flagship"
    assert parsed["record_id"] == "r1"
    assert parsed["record_hashes"] == ["abc123"]

    tracer = get_tracer("buttermilk.test")
    assert tracer is not None
    with record_span("buttermilk.call", {"run_id": "run_1"}) as span:
        assert span is not None
