# Buttermilk Documentation

Authoritative architectural decisions, v2.0 technical specifications, and release plan for Buttermilk (**"Buttermilk observes; projects evaluate"**).

## Where to Start

- [`README.md`](../README.md): Project positioning, v2.0 scope boundary, and zero-compatibility cuts from 0.x.
- [`docs/specs/README.md`](specs/README.md): v2.0 technical specifications:
  - [`v2-architecture.md`](specs/v2-architecture.md): HASS user stories, v2.0 boundaries, generic `httpx` Observable API Wrapper, OpenRouter-default adapter, zero-compat interfaces, and failure-prevention invariants.
  - [`observation-and-manifest-schema.md`](specs/observation-and-manifest-schema.md): `Record`, `RunManifest`, `Observation` (verbatim `raw_response`, `record_hashes[]`), backfill anti-join key, and schema versioning.
  - [`connectors-and-configuration.md`](specs/connectors-and-configuration.md): `buttermilk.collect(...)`, flat `$schema`-validated `buttermilk.yaml`, `fsspec` JSONL + `[s3]`/`[gcs]`, serverless runners.
- [`docs/adr/README.md`](adr/README.md): MADR architectural decision records (`0001` through `0006`).
- [`docs/plans/v2-release-plan.md`](plans/v2-release-plan.md): Zero-backwards-compatibility v2.0 release plan, cut matrix, probes, and phases.
- [`docs/ci-and-known-defects.md`](ci-and-known-defects.md): Active CI checks, `dev` branch ruleset notes, and 0.x boundary notes.
- [`CONTRIBUTING.md`](../CONTRIBUTING.md): Development workflow (`uv`), test markers, coding conventions, and release process.

## Archival 0.x Design Context

- [`design/pr435-caching-redesign.md`](design/pr435-caching-redesign.md): Historical 0.x `litellm` prompt-caching analysis kept for provenance.

If anything in these documents conflicts with observed repository behavior, [open an issue](https://github.com/qut-dmrc/buttermilk/issues/new/choose).
