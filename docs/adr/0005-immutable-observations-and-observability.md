# Separate Append-Only Verbatim Observations from Vendor-Neutral OTel and structlog Telemetry

## Context and Problem Statement

Buttermilk v1 mixed scholarly research outputs, intermediate record caches (`.cache/records/`), error records, and execution telemetry inside `ExecutionTrace` rows uploaded asynchronously to BigQuery alongside unpinned `traceloop-sdk` OpenLLMetry auto-instrumentors and legacy `weave` no-op stubs. That blurred mutable debug traces with primary research datasets and risked silent data loss when telemetry schemas shifted. How should v2.0 isolate scholarly observations from operational observability?

## Considered Options

- Continue writing unified `ExecutionTrace` records to BigQuery as both trace log and dataset of record.
- Couple operational telemetry to `pydantic_ai` (`Agent.instrument_all()` / `InstrumentationSettings`) and SaaS-specific `[telemetry]` extras.
- Strictly separate append-only `.jsonl` / `.jsonl.gz` `Observation` envelopes (persisting untouched wire `raw_response` JSON, `record_hashes[]` after stripping `reference_fields`, request/template provenance hashes, and explicit `status="error"` records) and immutable `RunManifest` artifacts from vendor-neutral operational telemetry (`opentelemetry-api` + `structlog` JSON logging, exporting standard OTLP spans via optional `[otel]` and `OTEL_EXPORTER_OTLP_ENDPOINT`).

## Decision Outcome

Chosen option: "Strictly separate append-only verbatim `raw_response` JSONL `Observation` envelopes and `RunManifest` from vendor-neutral `opentelemetry-api` + `structlog` operational telemetry", because scholarly evidence must remain immutable, untouched, and fail-loud independently of trace collector uptime, while standard OTLP spans work with any collector without framework or SaaS lock-in.

### Consequences

- Good, because research datasets never lose observations when telemetry sinks are disabled or filtered, and untouched wire `raw_response` JSON is preserved even when optional structured validation or usage/cost surfacing is enabled.
- Good, because `reference_fields` are stripped prior to call execution (failing loudly if forbidden keys leak) and per-item API errors are recorded explicitly as `status="error"` observations with `error_type` and `error_message` (never coerced to null outputs).
- Good, because core depends only on `opentelemetry-api` + `structlog` JSON logging, while OTLP export activates cleanly via optional `[otel]` and `OTEL_EXPORTER_OTLP_ENDPOINT`.
- Bad, because operational traces and primary observation envelopes live in distinct stores, joined via `run_id` and `record_id` / `record_hashes`.

## History

- Superseded v1 position: v1 exported `ExecutionTrace` objects via `TraceWriter`/`AsyncDataUploader` to BigQuery, left `get_weave_client()` no-op stubs in place, and bundled `traceloop-sdk` plus unimported GCP OTel exporters.
- Superseded early v2 draft: proposed `pydantic_ai` `Agent.instrument_all()` / `InstrumentationSettings`, Parquet/BigQuery `Observation` shards, and `[telemetry]` SaaS extras.
