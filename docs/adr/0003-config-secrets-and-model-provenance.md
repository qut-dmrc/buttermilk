# Use Python-First Entrypoint, Flat Schema-Validated YAML, Ephemeral Secrets, and Immutable Run Manifests

## Context and Problem Statement

Buttermilk v1 composed runtime state through nested Hydra/OmegaConf YAML overrides, hardcoded project-specific GCP project/bucket/table defaults, and cached Secret Manager LLM connection payloads indefinitely to `~/.cache/buttermilk/models/models.json` with no TTL or version check. Stale `models.json` files silently broke model resolution across registry updates, and multi-file configs obscured exact parameters used in a run. How should v2.0 handle configuration, secrets, model routing, and provenance?

## Considered Options

- Keep Hydra composition with disk-cached `models.json` fetched from Secret Manager.
- Use multi-file `study.yaml` + `models.yaml` with `pydantic-settings` and `genai-prices` / `models-dev` lookups.
- Expose a Python-first `buttermilk.collect(...)` entrypoint paired with one flat `$schema`-validated `buttermilk.yaml` (`extra="forbid"`), standard `${ENV_VAR}` interpolation, ephemeral runtime env/OIDC secret injection (zero disk secret cache), explicit researcher generation parameters, and an immutable `RunManifest`.

## Decision Outcome

Chosen option: "Expose `buttermilk.collect(...)` paired with one flat `$schema`-validated `buttermilk.yaml`, ephemeral env/OIDC secrets, and an immutable `RunManifest`", because eliminating multi-file config indirection and local `models.json` caching removes silent staleness while snapshotting resolved endpoint/adapter settings, OpenRouter `provider`/`zdr` routing, `reference_fields`, request/template provenance hashes, explicit generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`), operational `concurrency`/`backoff`, and git/lockfile SHAs preserves full reproducibility.

### Consequences

- Good, because secrets never touch `~/.cache` on disk, `RunManifest` and `Observation` outputs never serialize API keys or bearer tokens, and core configs contain zero hardcoded cloud projects, buckets, or secret names.
- Good, because publishing a JSON Schema (`$schema`) for `buttermilk.yaml` gives editors autocomplete and fails loudly (`extra="forbid"`) on unknown keys, unresolved `${ENV_VAR}` placeholders, or missing required parameters.
- Good, because `--dry-run` validates config schema, `${ENV_VAR}` resolution, `reference_fields` stripping, and prefix ordering with zero network calls before `--smoke` or full collection sweeps.
- Bad, because researchers must declare generation parameters and endpoint settings explicitly in `buttermilk.collect(...)` or `buttermilk.yaml` instead of relying on implicit global profiles.
- Bad, because v1 Hydra `_target_` CLI override syntax is dropped without a compatibility wrapper.

## History

- Superseded v1 position: v1 used `hydra-core` and `omegaconf` for recursive YAML composition, baked default GCP project/bucket/table IDs into `buttermilk/conf/`, and wrote Secret Manager model payloads indefinitely to `~/.cache/buttermilk/models/models.json`.
- Superseded early v2 draft: proposed separate `study.yaml` + `models.yaml` files with `pydantic-settings` and `genai-prices` / `models-dev` price-table snapshots.
