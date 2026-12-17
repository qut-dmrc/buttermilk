# Buttermilk Agent Instructions

## Path Discovery

Read `.agents/INDEX.md` before exploring the repository. If a documented path is missing, halt and report rather than guessing or scanning outside the repository root.

## Core Thesis and Transition State

**Buttermilk observes; projects evaluate.** Target v2.0 architecture is governed by `.agent/rules/` (`techstack.md`, `config.md`, `STYLE.md`, `tests.md`), `docs/specs/`, `docs/adr/`, and `docs/plans/v2-release-plan.md`. While `buttermilk/` still holds 0.x modules during transition, write new specs, designs, and v2 code exclusively for the v2.0 target boundary without legacy compatibility wrappers.

## Fail-Loud and Immutability Rules

Research integrity requires explicit failures and uncorrupted observation records:

- Raise errors immediately on invalid config (`extra="forbid"`), missing secrets, schema mismatches, or sink write failures.
- Keep append-only `.jsonl` / `.jsonl.gz` observation envelopes (persisting untouched wire `raw_response` JSON) and immutable `RunManifest` artifacts strictly separated from operational `structlog` JSON logs and `opentelemetry-api` OTLP spans.
- Strip configured `reference_fields` prior to call execution and record input stimulus SHA-256 hashes (`record_hashes[]`), coerce zero failed responses to null outputs, and never mutate or overwrite persisted observation records.

## Methodology Belongs to the Researcher

Model selection, prompt templates, and generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`) are methodological choices. Require explicit researcher specification in `buttermilk.collect(...)` or `buttermilk.yaml` and record resolved settings (endpoint/adapter, OpenRouter `provider`/`zdr` routing, request/template provenance hashes, operational concurrency/backoff) in `RunManifest`; never invent hidden generation defaults.

## Testing and Dependency Discipline

- Manage Python (`>=3.11` target) environments with `uv` (`uv sync --locked --group dev`).
- Use `httpx.MockTransport` and boundary-only mocks (network, `fsspec` storage, OIDC/env, subprocess/MCP, clock); never mock internal `buttermilk` logic.
- Follow `.agent/rules/general-tools.md`, `.agent/rules/config.md`, `.agent/rules/techstack.md`, `.agent/rules/STYLE.md`, and `.agent/rules/tests.md`.
