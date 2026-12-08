# Buttermilk Style and Boundary Conventions

## Observation vs. Evaluation Separation

**Buttermilk observes; projects evaluate.**

- Core `buttermilk` modules capture stimuli, responses, usage, and errors into schema-versioned `Observation` and `RunManifest` artifacts.
- Keep domain corpora, dbt/SQL transformations, validity filtering, IRR statistics, and study-specific scoring inside project repositories created from the study template—never inside `buttermilk`.
- Never leak reference/ground-truth labels into prompt inputs during observation runs.

## Code and Schema Conventions

- **License headers**: Start every new Python file with `# SPDX-License-Identifier: GPL-3.0-or-later`.
- **Naming**: Use domain-neutral observation vocabulary (`Record`, `RunManifest`, `Observation`, `ObservationProducer`, `ObservationSink`) and capability-tier or alias identifiers (`flagship`, `mid-tier`, `fast`, `model_alias`) rather than hardcoding study names or concrete model versions in instructions or reusable code.
- **Explicit Parameters**: Require researchers to declare generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`) explicitly; never invent default parameter values inside library code.
- **Batch & Backfill Invariants**: Key every batch item with a deterministic unique `custom_id` validated 1:1 on collection, and compute targeted anti-join backfills on `(record_id, record_hash, producer_id, prompt_hash, model_alias, repeat_idx)` to prevent Cartesian multiplication.

## Structured Logging and Error Handling

- Emit structured events via `structlog` with explicit contextual fields (`run_id`, `producer_id`, `record_id`, `record_hash`, `custom_id`) instead of interpolated prose log strings.
- Raise clear, actionable errors immediately on contract, schema, or sink failures; record per-item inference errors explicitly as `status="error"` observations with diagnostic `error_type` and `error_message`.

## Formatting and Linting

- Format and lint Python with `ruff` (`pyproject.toml`, 150-character line length).
- Format Markdown, JSON, YAML, TOML, and Dockerfiles with `dprint` per `dprint.json`.
