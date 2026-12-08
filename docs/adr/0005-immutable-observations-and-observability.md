# Separate Write-Once Observation Records from Version-Pinned OTel Operational Telemetry

## Context and Problem Statement

Buttermilk v1 mixed scholarly research outputs, intermediate record caches (`.cache/records/`), error records, and execution telemetry inside `ExecutionTrace` rows uploaded asynchronously to BigQuery alongside unpinned `traceloop-sdk` OpenLLMetry auto-instrumentors and legacy `weave` no-op stubs. That blurred mutable debug traces with primary research datasets and risked silent data loss when telemetry schemas shifted. How should v2.0 isolate scholarly observations from operational observability?

## Considered Options

- Continue writing unified `ExecutionTrace` records to BigQuery as both trace log and dataset of record.
- Strictly separate write-once, schema-versioned `Observation` + `RunManifest` Parquet artifacts (fail-loud on write or validation failure) from operational telemetry (`structlog` structured JSON logs plus version-pinned OpenTelemetry GenAI semantic-convention spans to local JSONL or optional Arize Phoenix / MLflow 3).
- Outsource primary observation persistence to an external LLM observability SaaS platform.

## Decision Outcome

Chosen option: "Strictly separate write-once `Observation` artifacts from `structlog` + version-pinned OTel GenAI operational telemetry", because scholarly evidence must remain immutable, self-contained, and fail-loud independently of trace collector uptime or backend changes.

### Consequences

- Good, because research datasets never lose observations when telemetry sinks are disabled or filtered, and every failed observation cell is recorded loudly with explicit status and error provenance.
- Good, because pinning OpenTelemetry GenAI semantic conventions avoids unversioned instrumentation drift (`traceloop-sdk`) while supporting local JSONL, Arize Phoenix, or MLflow 3 inspection.
- Bad, because diagnostics and primary results live in distinct stores (OTel JSONL/Phoenix/MLflow vs Parquet `Observation` shards), joined via `run_id` and `observation_id`.

## History

- Superseded v1 position: v1 exported `ExecutionTrace` objects via `TraceWriter`/`AsyncDataUploader` to BigQuery, left `get_weave_client()` no-op stubs in place, and bundled `traceloop-sdk` plus unimported GCP OTel exporters.
