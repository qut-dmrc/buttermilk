# Buttermilk Style and Boundary Conventions

## Observation vs. Evaluation Separation

**Buttermilk observes; projects evaluate.**

- Core `buttermilk` modules wrap external API calls (LLM/omnimodal endpoints, external COTS moderation APIs, and REST/GraphQL data sources) via one generic `httpx` Observable API Wrapper and persist `record_hashes[]`, untouched wire `raw_response` JSON, usage/cost metadata, and errors into schema-versioned observation envelopes and `RunManifest` artifacts.
- Keep domain corpora, dbt/SQL transformations, validity filtering, IRR statistics, and study-specific scoring inside project repositories (dbt and study scaffolding live in the separate academicOps research-pipeline template), never inside `buttermilk`.
- Strip configured `reference_fields` during input preparation prior to call execution; fail loudly if forbidden reference keys leak into outbound payloads.

## Code and Schema Conventions

- **License headers**: Start every new Python file with `# SPDX-License-Identifier: GPL-3.0-or-later`.
- **Naming**: Use domain-neutral observation vocabulary (`Record`, `RunManifest`, `Observation`, `ObservableWrapper`, `OpenAIAdapter`, `ObservationSink`) and capability-tier or alias identifiers (`flagship`, `mid-tier`, `fast`, `model_alias`) rather than hardcoding study names or concrete model versions in instructions or reusable code.
- **Verbatim `raw_response` & Provenance**: Persist the untouched wire JSON response as `raw_response` on every observation envelope alongside `record_hashes[]` (SHA-256 of stripped stimulus inputs) and request/template provenance hashes. Optional structured JSON-schema validation and LLM usage/cost surfacing never strip or mutate `raw_response`.
- **Explicit Parameters vs. Operational Policy**: Require researchers to declare generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`) explicitly; keep operational `concurrency` and `backoff` rate-limit defaults configurable and recorded in `RunManifest`.
- **Prefix Caching Order**: Assemble a single leading system block (static instructions, criteria/codebook, output schema) with Anthropic `cache_control` breakpoints deterministically before per-record variable turns so provider prefix caching hits reliably.
- **Append-Only Storage**: Write append-only `.jsonl` / `.jsonl.gz` observation envelopes via `fsspec` (with optional `[dlt]` loading typing `raw_response` as `data_type="json"`); never overwrite or mutate persisted observation files.

## Structured Logging and Error Handling

- Emit structured events via `structlog` JSON logging with explicit contextual fields (`run_id`, `endpoint`, `record_id`, `record_hashes`) instead of interpolated prose log strings, alongside vendor-neutral `opentelemetry-api` spans (exported over OTLP when `[otel]` and `OTEL_EXPORTER_OTLP_ENDPOINT` are configured).
- Raise clear, actionable errors immediately on contract, schema, or sink failures; record per-item API/inference errors explicitly as `status="error"` observations with diagnostic `error_type` and `error_message`.

## Formatting and Linting

- Format and lint Python with `ruff` (`pyproject.toml`, 150-character line length) and check types with `mypy`.
- Format Markdown, JSON, YAML, TOML, and Dockerfiles with `dprint` via local `pre-commit` (`dprint.json`).
