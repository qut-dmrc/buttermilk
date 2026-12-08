# Examples and Study Starter

> **v2.0 Transition Notice**: Existing scripts, notebooks, and subdirectories here (`dbr/`, `imagetool/`, `tests/`, `typed_config_example.py`, `visualization_examples.py`, `VISUALIZATION.md`, `nb.ipynb`, `tmdb.ipynb`) are outgoing **0.x** artifacts scheduled for retirement or extraction in [`docs/plans/v2-release-plan.md`](../docs/plans/v2-release-plan.md). Do not treat them as v2.0 templates.

## Incoming `examples/study-starter/` (v2.0 Target)

Buttermilk v2.0 ships a plain, self-contained `examples/study-starter/` directory with zero cross-repo Copier fragments:

- `buttermilk.yaml`: Single flat `CollectConfig`-validated YAML configuration (`extra="forbid"`, `# yaml-language-server: $schema=...` modeline, strict `${ENV_VAR}` interpolation, explicit `GenerationParams`).
- `run.py`: Python-first `buttermilk.collect(...)` and `buttermilk.http_endpoint(...)` entrypoint for chained, conditional, targeted-backfill, or dynamic REST/GraphQL collection flows.
- `prompts/`, `corpus/`, `observations/`, `dbt/`, `analysis/`: Project-owned templates, stripped inputs (`reference_fields`), append-only `.jsonl.gz` observation sinks + `RunManifest` JSON, and downstream analytical models.

See [`docs/specs/connectors-and-study-template.md`](../docs/specs/connectors-and-study-template.md) for the full `CollectConfig` schema, `buttermilk.collect(...)` contract, and validated multi-study archetype examples.
