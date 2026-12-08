# Architectural Decision Records

This directory holds Markdown Architectural Decision Records ([MADR](https://adr.github.io/madr/)) for Buttermilk v2.0. Each record documents an architectural decision, the alternatives considered, its consequences, and superseded positions under `## History`.

## Index

| ADR                                                      | Title                                                                                                   | Status   |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- | -------- |
| [0001](0001-v2-scope-and-observation-boundary.md)        | Define v2.0 Scope Around Stateless Observation Capture                                                  | Accepted |
| [0002](0002-llm-client-and-batch-strategy.md)            | Unify Observation Calls in a Generic httpx Observable API Wrapper with an OpenRouter-Default Adapter    | Accepted |
| [0003](0003-config-secrets-and-model-provenance.md)      | Use Python-First Entrypoint, Flat Schema-Validated YAML, Ephemeral Secrets, and Immutable Run Manifests | Accepted |
| [0004](0004-orchestration-and-data-connectors.md)        | Adopt Stateless Async Execution, Universal fsspec JSONL Storage, and Optional dlt                       | Accepted |
| [0005](0005-immutable-observations-and-observability.md) | Separate Append-Only Verbatim Observations from Vendor-Neutral OTel and structlog Telemetry             | Accepted |
| [0006](0006-external-tools-via-mcp.md)                   | Isolate External Corpora and Tools Behind an Optional MCP (2026-07-28) Client Boundary                  | Accepted |

## Amending Decisions

When an architectural decision changes, update the existing record in place to reflect current architecture, moving the superseded rationale to a concise entry under `## History`.
