# Buttermilk Style and Boundary Conventions

## Observation vs. Evaluation Separation

**Buttermilk observes; projects evaluate.**

- Core `buttermilk` modules capture stimuli, responses, usage, and errors into schema-versioned `Observation` and `RunManifest` artifacts.
- Keep domain corpora, dbt/SQL transformations, validity filtering, IRR statistics, and study-specific scoring inside project repositories (guided by `examples/study-starter/` and institutional Copier snippets), never inside `buttermilk`.
- Strip gold/reference labels during corpus loading prior to `Record` construction; fail loudly if forbidden label keys appear on input records.

## Code and Schema Conventions

- **License headers**: Start every new Python file with `# SPDX-License-Identifier: GPL-3.0-or-later`.
- **Naming**: Use domain-neutral observation vocabulary (`Record`, `RunManifest`, `Observation`, `ObservationProducer`, `BatchProducer`, `ObservationSink`) and capability-tier or alias identifiers (`flagship`, `mid-tier`, `fast`, `model_alias`) rather than hardcoding study names or concrete model versions in instructions or reusable code.
- **Explicit Parameters vs. Operational Policy**: Require researchers to declare generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`) explicitly; keep operational `concurrency` and `backoff` rate-limit defaults configurable per provider and recorded in `RunManifest.execution_env`.
- **Batch & Backfill Invariants**: Key every batch item with a deterministic unique `custom_id` persisted in the durable sink and validated 1:1 on collection (emitting `BatchMissingResponse` error rows and failing loudly unless `--allow-partial` is passed), and compute NULL-safe anti-join backfills over `(record_id, record_hash, producer_id, COALESCE(prompt_hash, ''), model_alias, repeat_idx)` to avoid Cartesian multiplication.

## Structured Logging and Error Handling

- Emit structured events via `structlog` with explicit contextual fields (`run_id`, `producer_id`, `record_id`, `record_hash`, `custom_id`) instead of interpolated prose log strings, alongside native `pydantic_ai` OpenTelemetry GenAI operational spans (`Agent.instrument_all()` / `InstrumentationSettings`).
- Raise clear, actionable errors immediately on contract, schema, or sink failures; record per-item inference errors explicitly as `status="error"` observations with diagnostic `error_type` and `error_message`.

## Formatting and Linting

- Format and lint Python with `ruff` (`pyproject.toml`, 150-character line length) and check types with `mypy`.
- Format Markdown, JSON, YAML, TOML, and Dockerfiles with `dprint` via local `pre-commit` (`dprint.json`).
