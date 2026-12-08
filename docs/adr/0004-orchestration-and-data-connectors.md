# Adopt Stateless Single-Run Steps, dlt/DuckDB/Polars Parquet Storage, and Serverless Job Runners

## Context and Problem Statement

Buttermilk v1 embedded an AutoGen-derived pub/sub bus (`Orchestrator`, `HostAgent`, `StructuredLLMHostAgent`), continuous queue loops (`Consumer`), a FastAPI WebSocket `SessionManager`, and a Slack bot while defaulting to BigQuery/GCS storage. Running multi-agent chat loops per record magnified API fan-out costs, coupled core to persistent daemons, and hindered portable local analysis. How should v2.0 execute observation sweeps and persist data connectors?

## Considered Options

- Maintain v1 A2A groupchat orchestration, long-lived daemons, and BigQuery-first storage.
- Run stateless CLI/Python single-run and shard-step entrypoints (runnable locally via `uv`, on Cloud Run Jobs + Cloud Workflows or Hugging Face Jobs `hf jobs uv run`, with optional Prefect 3 Push Work Pools) backed by `dlt`/DuckDB/Polars writing immutable Parquet shards versioned via Git/DVC or `hf://` (making BigQuery/GCS optional extras).
- Introduce a resident FastAPI + task-broker worker cluster inside core `buttermilk`.

## Decision Outcome

Chosen option: "Stateless single-run steps with `dlt`/DuckDB/Polars Parquet shards and serverless job runners", because HASS observation sweeps are embarrassingly parallel batch/shard computations that benefit from idempotent targeted backfills, local-first analytical portability, and zero always-on server maintenance.

### Consequences

- Good, because removing `GroupchatProcessor`, `HostAgent`, `Consumer`, `SessionManager`, `slackbot`, and `recoveryrunner` cuts polling loops, daemon state, and WebSocket concurrency complexity.
- Good, because `dlt`, DuckDB, and Polars give researchers fast SQL/DataFrame queries over local or `hf://`/DVC Parquet shards without mandatory GCP setup, while still supporting BigQuery/GCS destinations as optional extras.
- Bad, because interactive multi-agent conversation flows and real-time Slack/Web UI bots are no longer provided by core Buttermilk.

## History

- Superseded v1 position: v1 orchestrated agent discussions over `@message_handler` topics (`orchestrators/groupchat.py`, `agents/flowcontrol/`), ran background `SessionManager` cleanup and `Consumer` loops, and assumed BigQuery/GCS as default persistence.
