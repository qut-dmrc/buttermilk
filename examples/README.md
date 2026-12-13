# Examples and Study Starter

> **v2.0 Transition Notice**: Legacy 0.x examples have been retired per [`docs/plans/v2-release-plan.md`](../docs/plans/v2-release-plan.md). The self-contained `examples/study-starter/` directory is scheduled for Phase 3.

## Planned `examples/study-starter/` (Phase 3)

Buttermilk v2.0 will ship a plain, self-contained `examples/study-starter/` directory with zero cross-repo Copier fragments:

- `buttermilk.yaml`: Single flat `CollectConfig`-validated YAML configuration (`extra="forbid"`, `# yaml-language-server: $schema=...` modeline, strict `${ENV_VAR}` interpolation, explicit `GenerationParams`).
- `run.py`: Python-first `buttermilk.collect(...)` and `buttermilk.http_endpoint(...)` entrypoint for COTS/REST endpoints, chained passes, or targeted backfill flows.
- `prompts/`, `corpus/`, `observations/`, `dbt/`, `analysis/`: Project-owned templates, stripped inputs (`reference_fields`), append-only `.jsonl.gz` observation sinks + `RunManifest` JSON, and downstream analytical models.

See [`docs/specs/connectors-and-study-template.md`](../docs/specs/connectors-and-study-template.md) for the full `CollectConfig` schema, `buttermilk.collect(...)` contract, and validated multi-study archetype examples.
