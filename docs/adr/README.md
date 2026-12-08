# Architectural Decision Records

This directory holds Markdown Architectural Decision Records ([MADR](https://adr.github.io/madr/)) for Buttermilk v2.0. Each record documents an architectural decision, the alternatives considered, its consequences, and the superseded v1 position under `## History`.

## Index

| ADR                                                      | Title                                                                                           | Status   |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | -------- |
| [0001](0001-v2-scope-and-observation-boundary.md)        | Define v2.0 Scope Around Stateless Observation Capture                                          | Accepted |
| [0002](0002-llm-client-and-batch-strategy.md)            | Replace LiteLLM and Bespoke Wrappers with pydantic-ai-slim and ObservationProducer              | Accepted |
| [0003](0003-config-secrets-and-model-provenance.md)      | Use pydantic-settings, Ephemeral Secret Injection, and Immutable Run Manifests                  | Accepted |
| [0004](0004-orchestration-and-data-connectors.md)        | Adopt Stateless Single-Run Steps, dlt/DuckDB/Polars Parquet Storage, and Serverless Job Runners | Accepted |
| [0005](0005-immutable-observations-and-observability.md) | Separate Write-Once Observation Records from Version-Pinned OTel Operational Telemetry          | Accepted |
| [0006](0006-external-tools-via-mcp.md)                   | Isolate External Corpora and Tools Behind an MCP (2026-07-28) Client Boundary                   | Accepted |

## Amending Decisions

When an architectural decision changes, update the existing record in place to reflect current architecture, moving the superseded rationale to a concise entry under `## History`.
