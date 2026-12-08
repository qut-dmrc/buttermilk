# Buttermilk Agent Instructions

## Path Discovery

Read `.agents/INDEX.md` before exploring the repository. If a documented path is missing, halt and report rather than guessing or scanning outside the repository root.

## Core Thesis and Transition State

**Buttermilk observes; projects evaluate.** Target v2.0 architecture is governed by `docs/specs/README.md` and `docs/adr/README.md`. While `buttermilk/` still holds 0.x modules during transition, write new specs, designs, and v2 plans exclusively for the v2.0 target boundary with zero backwards-compatibility shims.

## Fail-Loud and Immutability Rules

Research integrity requires explicit failures and uncorrupted observation records:

- Raise errors immediately on invalid config, missing secrets, schema mismatches, duplicate/unmatched batch `custom_id` values, or sink write failures.
- Keep write-once `Observation` and `RunManifest` artifacts strictly separated from operational `structlog` / OpenTelemetry diagnostic spans.
- Never coerce failed model responses into silent empty outputs, and never overwrite existing Parquet shards during backfills.

## Methodology Belongs to the Researcher

Model selection, prompt templates, and generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`) are methodological choices. Require explicit researcher specification in study configuration and record resolved settings in `RunManifest`; never invent hidden library defaults.

## Testing and Dependency Discipline

- Manage environments with `uv` (`uv sync --extra dev`, `uv run pytest ...`).
- Mock only external boundaries (network APIs, subprocesses, clock, filesystem, environment variables); never mock internal `buttermilk` logic.
- Follow `.agent/rules/config.md`, `.agent/rules/techstack.md`, `.agent/rules/STYLE.md`, and `.agent/rules/tests.md`.
