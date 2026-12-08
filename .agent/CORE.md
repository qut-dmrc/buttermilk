# Buttermilk Agent Instructions

## Path Discovery

Read `.agents/INDEX.md` before exploring the repository. If a documented path is missing, halt and report rather than guessing or scanning outside the repository root.

## Core Thesis and Transition State

**Buttermilk observes; projects evaluate.** Target v2.0 architecture is governed by `docs/specs/README.md`, `docs/adr/README.md`, and `docs/plans/v2-release-plan.md`. While `buttermilk/` still holds 0.x modules during transition, write new specs, designs, and v2 plans exclusively for the v2.0 target boundary without legacy compatibility wrappers.

## Fail-Loud and Immutability Rules

Research integrity requires explicit failures and uncorrupted observation records:

- Raise errors immediately on invalid config, missing secrets, schema mismatches, duplicate/unmatched/missing batch `custom_id` values (unless `--allow-partial` is explicitly requested), or sink write failures.
- Keep write-once `Observation` and `RunManifest` artifacts strictly separated from operational `structlog` / OpenTelemetry GenAI spans (`Agent.instrument_all()` / `InstrumentationSettings`).
- Strip reference labels prior to `Record` construction, coerce zero failed responses to null outputs, and never overwrite existing Parquet shards during backfills.

## Methodology Belongs to the Researcher

Model selection, prompt templates, and generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`) are methodological choices. Require explicit researcher specification in study `models.yaml` and record resolved settings (`hosting_provider`, `serving_region`, prompt hashes, operational concurrency/backoff) in `RunManifest`; never invent hidden generation defaults.

## Testing and Dependency Discipline

- Manage Python (`>=3.11` target) environments with `uv` (`uv sync --locked --group dev`).
- Use `pydantic_ai` `TestModel`/`FunctionModel` and boundary-only mocks (network, cloud SDKs, filesystem, clock, env vars); never mock internal `buttermilk` logic.
- Follow `.agent/rules/config.md`, `.agent/rules/techstack.md`, `.agent/rules/STYLE.md`, and `.agent/rules/tests.md`.
