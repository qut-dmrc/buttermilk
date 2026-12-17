# Adopt Stateless Async Execution and Universal fsspec JSONL Storage

## Context and Problem Statement

Buttermilk v1 embedded an AutoGen-derived pub/sub bus (`Orchestrator`, `HostAgent`, `StructuredLLMHostAgent`), continuous queue loops (`Consumer`), a FastAPI WebSocket `SessionManager`, and a Slack bot while coupling core defaults strictly to internal BigQuery/GCS projects. An interim v2 draft still pulled `duckdb`, `polars`, and `pyarrow` into core dependencies for Parquet storage. How should v2.0 execute observation sweeps and persist data without heavy core dependencies?

## Considered Options

- Maintain v1 A2A groupchat orchestration, long-lived daemons, and hardcoded project BigQuery defaults.
- Bundle `duckdb`, `polars`, and `pyarrow` in core for local Parquet alongside `[gcp]` BigQuery sinks.
- Run stateless async/streaming execution (`buttermilk.collect(...)` and CLI entrypoints on local `uv`, Cloud Run Jobs + Cloud Workflows, `hf jobs uv run`, or external Prefect 3 Push Work Pools) writing append-only `.jsonl` / `.jsonl.gz` observation envelopes via `fsspec` (`file://`, `s3://` + `endpoint_url` via `[s3]`, `gs://` via `[gcs]`, `az://`, `hf://`).

## Decision Outcome

Chosen option: "Stateless async/streaming execution with universal `fsspec` JSONL storage", because append-only `.jsonl` / `.jsonl.gz` over `fsspec` handles local disks, S3-compatible object stores (AWS S3, Cloudflare R2, Backblaze B2, MinIO), GCS, Azure, and Hugging Face with zero heavy binary data dependencies in core. Loading observations into a SQL warehouse or paginating a REST API is left to the study, which can point any loader at the JSONL files; Buttermilk ships no extra for it.

### Consequences

- Good, because removing `GroupchatProcessor`, `HostAgent`, `Consumer`, `SessionManager`, `slackbot`, and `recoveryrunner` cuts polling loops, daemon state, and WebSocket concurrency complexity.
- Good, because dropping `duckdb`, `polars`, `pyarrow`, `DVC`, and hardcoded Parquet from core keeps `buttermilk` ultra-lean while supporting every major object store through `fsspec` and thin `[s3]` / `[gcs]` extras.
- Good, because Prefect 3 Push Work Pools, Cloud Run Jobs, and `hf jobs uv run` execute the stateless `buttermilk` CLI or Python entrypoint directly without wrapper code inside `buttermilk`.
- Bad, because interactive multi-agent conversation flows and real-time Slack/Web UI bots are no longer provided by core Buttermilk, and SQL/Parquet analytics run downstream in study repositories.

## History

- Superseded v1 position: v1 orchestrated agent discussions over `@message_handler` topics (`orchestrators/groupchat.py`, `agents/flowcontrol/`), ran background `SessionManager` cleanup and `Consumer` loops, and hardcoded internal BigQuery/GCS infrastructure in default YAML configs.
- Superseded early v2 draft: proposed `duckdb`, `polars`, and `pyarrow` in core for local Parquet shards alongside `[gcp]` and `[warehouse]` extras.
- Superseded v2 position: offered a thin optional `[dlt]` extra for loading observations into SQL warehouses (with `raw_response` typed as JSON) and for declarative `rest_api` pagination. Buttermilk had no `dlt` code, so the extra only pinned a dependency; dropped because studies can install and run `dlt`, or any other loader, against the JSONL files themselves.
