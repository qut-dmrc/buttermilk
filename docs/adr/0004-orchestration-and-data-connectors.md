# Adopt Stateless Single-Run Steps, Parquet/BigQuery Connectors, and Serverless Job Runners

## Context and Problem Statement

Buttermilk v1 embedded an AutoGen-derived pub/sub bus (`Orchestrator`, `HostAgent`, `StructuredLLMHostAgent`), continuous queue loops (`Consumer`), a FastAPI WebSocket `SessionManager`, and a Slack bot while coupling core defaults strictly to internal BigQuery/GCS projects. Running multi-agent chat loops per record magnified API fan-out costs and coupled core to persistent daemons, while hardcoding project GCP tables blocked standalone local runs. How should v2.0 execute observation sweeps and support both local and institutional data connectors?

## Considered Options

- Maintain v1 A2A groupchat orchestration, long-lived daemons, and hardcoded project BigQuery defaults.
- Run stateless CLI/Python single-run and shard-step entrypoints (local `uv`, Cloud Run Jobs + Cloud Workflows, `hf jobs uv run`, or external Prefect 3 Push Work Pools invoking the CLI directly) supporting first-class local Parquet + DuckDB/Polars storage alongside first-class `[gcp]` BigQuery/GCS sinks via optional `[warehouse]` (`dlt`) and `[hf]` (`hf://`) connectors.
- Introduce a resident FastAPI + task-broker worker cluster inside core `buttermilk`.

## Decision Outcome

Chosen option: "Stateless single-run steps with first-class local Parquet/DuckDB and `[gcp]` BigQuery/GCS connectors on serverless runners", because HASS observation sweeps need idempotent targeted backfills and zero always-on server maintenance while serving both single-scholar local DuckDB/Polars workflows and multi-researcher BigQuery/GCS pipelines equally.

### Consequences

- Good, because removing `GroupchatProcessor`, `HostAgent`, `Consumer`, `SessionManager`, `slackbot`, and `recoveryrunner` cuts polling loops, daemon state, and WebSocket concurrency complexity.
- Good, because keeping `dlt` inside optional `[warehouse]`/`[gcp]` extras lets lean local runs read and write write-once Parquet shards in DuckDB/Polars while institutional teams load cleanly into BigQuery/GCS without core bloat.
- Good, because Prefect 3 Push Work Pools execute the stateless `buttermilk` CLI directly without needing wrapper code inside `buttermilk`.
- Bad, because interactive multi-agent conversation flows and real-time Slack/Web UI bots are no longer provided by core Buttermilk.

## History

- Superseded v1 position: v1 orchestrated agent discussions over `@message_handler` topics (`orchestrators/groupchat.py`, `agents/flowcontrol/`), ran background `SessionManager` cleanup and `Consumer` loops, and hardcoded internal BigQuery/GCS infrastructure in default YAML configs.
