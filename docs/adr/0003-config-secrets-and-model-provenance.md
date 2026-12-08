# Use pydantic-settings, Ephemeral Secret Injection, and Immutable Run Manifests

## Context and Problem Statement

Buttermilk v1 composed runtime state through nested Hydra/OmegaConf YAML overrides, hardcoded project-specific GCP project/bucket/table defaults, and cached Secret Manager LLM connection payloads indefinitely to `~/.cache/buttermilk/models/models.json` with no TTL or version check. Stale `models.json` files silently broke model resolution across registry updates, and Hydra package overrides obscured exact parameters used in a run. How should v2.0 handle configuration, secrets, model routing, and provenance?

## Considered Options

- Keep Hydra composition with disk-cached `models.json` fetched from Secret Manager.
- Use `pydantic-settings` with ephemeral runtime env/OIDC Secret Manager injection (no disk secret cache), repo-local YAML model aliases requiring explicit researcher parameters plus `hosting_provider` and `serving_region`, and `genai-prices` / `models-dev` metadata snapshotted at run start into an immutable `RunManifest`.
- Pass unvalidated environment dicts directly to runner functions without alias files or price snapshots.

## Decision Outcome

Chosen option: "Use `pydantic-settings`, ephemeral runtime secret injection, repo-local YAML model aliases, and immutable Run Manifests", because eliminating local `models.json` caching removes silent credential/registry staleness while snapshotting resolved provider IDs, `hosting_provider`, `serving_region`, prompt hashes, and `genai-prices` / `models-dev` tables preserves reproducibility and pre-run cost estimation.

### Consequences

- Good, because secrets never touch `~/.cache` on disk and core configs contain zero hardcoded cloud projects, buckets, or secret names.
- Good, because every observation shard links to an immutable `RunManifest` recording exact model IDs, `hosting_provider`, `serving_region`, parameters (`temperature`, `max_tokens`, `top_p`, `seed`), operational concurrency/backoff policy, lockfile hash, git SHA, and pricing snapshot.
- Bad, because researchers must specify generation parameters and model aliases explicitly in study configs instead of relying on implicit global profiles.
- Bad, because v1 Hydra `_target_` CLI override syntax is dropped without a compatibility wrapper.

## History

- Superseded v1 position: v1 used `hydra-core` and `omegaconf` for recursive YAML composition, baked default GCP project/bucket/table IDs into `buttermilk/conf/`, and wrote Secret Manager model payloads indefinitely to `~/.cache/buttermilk/models/models.json`.
