# SPDX-License-Identifier: GPL-3.0-or-later
"""Structured JSON logging (structlog) and vendor-neutral OpenTelemetry tracing."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import structlog
from opentelemetry import trace

_STATE: dict[str, bool] = {"configured": False}


def _stderr_logger(*_args: Any) -> structlog.PrintLogger:
    """Operational logs go to stderr so stdout stays free for command output."""
    return structlog.PrintLogger(file=sys.stderr)


def _ensure_structlog_configured() -> None:
    if _STATE["configured"]:
        return
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=_stderr_logger,  # resolve sys.stderr per logger so redirected/captured stderr is honoured
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
    _STATE["configured"] = True


def get_logger(name: str = "buttermilk", **initial_values: Any) -> structlog.stdlib.BoundLogger:
    """Return a structured JSON structlog logger bound with initial context fields."""
    _ensure_structlog_configured()
    logger = cast(structlog.stdlib.BoundLogger, structlog.get_logger(name))
    if initial_values:
        return logger.bind(**initial_values)
    return logger


def configure_otel_if_enabled() -> bool:
    """Configure OTLP HTTP tracing if OTEL_EXPORTER_OTLP_ENDPOINT is set and [otel] is installed."""
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if not endpoint:
        return False

    try:
        otlp_mod = importlib.import_module("opentelemetry.exporter.otlp.proto.http.trace_exporter")
        sdk_trace_mod = importlib.import_module("opentelemetry.sdk.trace")
        sdk_export_mod = importlib.import_module("opentelemetry.sdk.trace.export")
    except ImportError as exc:
        msg = "OTEL_EXPORTER_OTLP_ENDPOINT is set, but optional [otel] dependencies are not installed"
        raise RuntimeError(msg) from exc

    if _STATE.get("otel_configured"):
        return True
    # Let the exporter read OTEL_EXPORTER_OTLP_[TRACES_]ENDPOINT itself: it appends the standard
    # /v1/traces path to the base endpoint, whereas endpoint=... is used verbatim (and would POST to "/").
    provider = sdk_trace_mod.TracerProvider()
    provider.add_span_processor(sdk_export_mod.BatchSpanProcessor(otlp_mod.OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _STATE["otel_configured"] = True
    return True


def get_tracer(name: str = "buttermilk") -> trace.Tracer:
    """Return a vendor-neutral opentelemetry-api Tracer."""
    return trace.get_tracer(name)


@contextmanager
def record_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[trace.Span]:
    """Context manager wrapping an opentelemetry-api span with optional attributes."""
    tracer = get_tracer("buttermilk")
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, str(value) if not isinstance(value, (bool, int, float, str)) else value)
        yield span
