# Documentation Index

Verified file map for agents working in the `buttermilk` repository. `.agent/rules/` defines the authoritative v2.0 doctrine, synchronized with `README.md`, `docs/specs/`, `docs/adr/`, and `docs/plans/v2-release-plan.md`.

## Agent Doctrine

- `.agent/CORE.md`: Core repository invariants (path discovery, fail-loud errors, researcher-explicit parameters, testing boundaries).
- `.agent/rules/general-tools.md`: Build general tools, never features for one client or project; simplicity and generalisability first.
- `.agent/rules/config.md`: v2.0 Python-first entrypoint (`buttermilk.collect(...)`), single flat `buttermilk.yaml` (`extra="forbid"`, `$schema`), ephemeral `${ENV_VAR}`/OIDC secrets, OpenRouter-default adapter, and `RunManifest` rules.
- `.agent/rules/techstack.md`: v2.0 dependency stack (generic `httpx` Observable API Wrapper, `fsspec` JSONL, `opentelemetry-api` + `structlog`), thin plumbing extras (`[s3]`, `[gcs]`, `[otel]`, `[dlt]`, `[mcp]`), batch deferral, and zero-compatibility cuts from 0.x.
- `.agent/rules/STYLE.md`: Observation/evaluation separation, verbatim `raw_response`, `reference_fields` stripping, logging, and formatting conventions.
- `.agent/rules/tests.md`: v2.0 testing standards (`--dry-run`, `httpx.MockTransport`, `reference_fields` stripping, verbatim `raw_response` JSONL persistence, prefix-clean `cache_control` ordering, loud error accounting).
- `CLAUDE.md`, `AGENTS.md`, `GEMINI.md`: Root entry points importing `.agent/CORE.md`.

## Positioning, Specs, and ADRs

- `README.md`: v2.0 positioning ("Buttermilk observes; projects evaluate") and scope cuts.
- `docs/README.md`: Documentation index.
- `docs/specs/README.md`: Technical specs (`v2-architecture.md`, `observation-and-manifest-schema.md`, `connectors-and-configuration.md`).
- `docs/adr/README.md`: MADRs `0001` through `0006`.
- `docs/plans/v2-release-plan.md`: v2.0 cut matrix, probe matrix, and release plan.
- `CONTRIBUTING.md`: `uv` setup, markers, GPL-3.0-or-later SPDX rule, release workflow.
- `pyproject.toml`: Dependencies, pytest markers, `ruff`, `mypy`, and entry-point config.

## v2.0 Package, Schema, & Test Layout

- `buttermilk/__init__.py`: Public v2.0 API exports (`collect`, `http_endpoint`, `load_records`, `load_config`, config/schema models).
- `buttermilk/config.py`: Flat `CollectConfig` loader (`LLMEndpoint`, `CorpusConfig`, `SinkConfig`, `extra="forbid"`, `${ENV_VAR}` resolution), Draft 2020-12 schema exporter, and ephemeral secret resolution.
- `buttermilk/schemas.py`: SemVer-versioned `Record`, `RunManifest`, `Observation` (`raw_response`, `record_hashes[]`), and `reference_fields` isolation checks.
- `buttermilk/wrapper.py`: Generic `httpx` `ObservableWrapper` and `http_endpoint(...)` helper.
- `buttermilk/adapters/openai.py`: Thin OpenRouter-default OpenAI-compatible `httpx` adapter (`OpenAIAdapter`).
- `buttermilk/sink.py`: Append-only `fsspec` `.jsonl` / `.jsonl.gz` `ObservationSink` and NULL-safe backfill key reader.
- `buttermilk/telemetry.py`: `structlog` JSON logger and `opentelemetry-api` span helper (optional `[otel]` OTLP export).
- `buttermilk/runner.py`: Stateless async/streaming `buttermilk.collect(...)` runner (`--dry-run`, `--smoke`, prefix-major scheduling, backfill).
- `buttermilk/cli.py`: Thin `typer` CLI (`buttermilk` entry-point).
- `schemas/buttermilk.schema.json`: Published Draft 2020-12 JSON Schema for `buttermilk.yaml`.
- `tests/`: Offline `httpx.MockTransport` and boundary-fake unit test suite.
