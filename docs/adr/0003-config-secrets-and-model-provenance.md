# Use Python-First Entrypoint, Flat Schema-Validated YAML, Ephemeral Secrets, and Immutable Run Manifests

## Context and Problem Statement

Buttermilk v1 composed runtime state through nested Hydra/OmegaConf YAML overrides, hardcoded project-specific GCP project/bucket/table defaults, and cached Secret Manager LLM connection payloads indefinitely to `~/.cache/buttermilk/models/models.json` with no TTL or version check. Stale `models.json` files silently broke model resolution across registry updates, and multi-file configs obscured exact parameters used in a run. How should v2.0 handle configuration, secrets, model routing, and provenance?

## Considered Options

- Keep Hydra composition with disk-cached `models.json` fetched from Secret Manager.
- Use multi-file `study.yaml` + `models.yaml` with `pydantic-settings` and `genai-prices` / `models-dev` lookups.
- Adopt expression-rich or assertion-coupled YAML conventions verbatim (GitHub Actions `strategy.matrix` `${{ ... }}` expressions and `include`/`exclude` patching, Promptfoo `promptfooconfig.yaml` Nunjucks/assertion hooks, or `dlt` declarative `rest_api` `{resources...}` path-interpolation DSLs inside YAML).
- Expose a Python-first `buttermilk.collect(...)` and `buttermilk.http_endpoint(...)` entrypoint paired with one flat `CollectConfig`-validated `buttermilk.yaml` (`LLMEndpoint` endpoints + `CorpusConfig` + `ConfigDict(extra="forbid")`, Draft 2020-12 `# yaml-language-server: $schema=...` modeline, strict single-purpose `${ENV_VAR}` interpolation without defaults, Jinja2 `StrictUndefined` isolated to `prompts/` files, ephemeral runtime env/OIDC secret injection, explicit researcher generation parameters, and an immutable `RunManifest`), keeping non-OpenAI-compatible COTS classifiers and custom REST/GraphQL endpoints in Python via `buttermilk.http_endpoint(..., endpoint_kind="cots" | "rest")`.

## Decision Outcome

Chosen option: "Expose `buttermilk.collect(...)` and `buttermilk.http_endpoint(...)` paired with one flat `CollectConfig`-validated `buttermilk.yaml`, ephemeral env/OIDC secrets, and an immutable `RunManifest`", because eliminating multi-file config indirection, local `models.json` caching, and YAML HTTP/expression DSL magic removes silent staleness and ambiguity while enforcing schema-level safety (`ConfigDict(extra="forbid")`, Draft 2020-12 `$schema` injected by export helper, `LLMEndpoint` + `CorpusConfig` models, mandatory `GenerationParams` on `LLMEndpoint`, and strict `${ENV_VAR}` resolution without defaults) and snapshotting resolved settings (with nullable `base_url` for dynamic-URL `http_endpoint` callables), OpenRouter-gated `provider`/`zdr` routing, `reference_fields`, unrendered `request_hash` / template provenance hashes, operational `concurrency`/`backoff`, and git/lockfile SHAs into `RunManifest`. Homogeneous LLM sweeps stay declarative in `buttermilk.yaml`; COTS moderation APIs, custom REST/GraphQL endpoints, chained single-record passes, and targeted non-Cartesian backfills stay in Python via `buttermilk.collect(...)` and `buttermilk.http_endpoint(...)`.

### Consequences

- Good, because secrets never touch `~/.cache` on disk, `RunManifest` and `Observation` outputs never serialize API keys or bearer tokens, and core configs contain zero hardcoded cloud projects, buckets, or secret names.
- Good, because exporting Draft 2020-12 JSON Schema (`schemas/buttermilk.schema.json`) from `CollectConfig.model_json_schema()` with injected `"$schema"` gives editors `# yaml-language-server: $schema=...` autocomplete and fails loudly (`extra="forbid"`) on unknown keys, unresolved or defaulted `${ENV_VAR}` placeholders, or `LLMEndpoint` entries missing explicit `GenerationParams`.
- Good, because keeping `buttermilk.yaml` strictly on `LLMEndpoint` while routing COTS/REST endpoints through `buttermilk.http_endpoint(..., endpoint_kind="cots" | "rest")` keeps the JSON Schema unified with Pydantic validation, isolates COTS/REST calls from LLM prompt and criteria multiplication, and preserves per-endpoint `repeats`/`concurrency`/`backoff` overrides.
- Good, because `RunManifest` also records which price library version and data a live run used, and the unit prices resolved for each endpoint (`RunManifest.prices`, `RunManifest.endpoints[*].prices`), so every recorded cost can be explained later. Prices are not part of `config_hash`: new prices never block resume or change an endpoint's identity, and there is no price setting in `buttermilk.yaml`.
- Good, because `--dry-run` / `dry_run=True` validates config schema, `${ENV_VAR}` resolution, `reference_fields` stripping, and prefix ordering with zero network calls before `--smoke` or full collection sweeps.
- Bad, because researchers must declare generation parameters and endpoint settings explicitly in `buttermilk.collect(...)` or `buttermilk.yaml` instead of relying on implicit global profiles or `${VAR:-default}` fallbacks.
- Bad, because v1 Hydra `_target_` CLI override syntax is dropped without a compatibility wrapper, and COTS/REST/conditional/dynamic-URL flows require a short Python `run.py` entrypoint instead of YAML HTTP DSLs or expressions.

## History

- Superseded v1 position: v1 used `hydra-core` and `omegaconf` for recursive YAML composition, baked default GCP project/bucket/table IDs into `buttermilk/conf/`, and wrote Secret Manager model payloads indefinitely to `~/.cache/buttermilk/models/models.json`.
- Superseded early v2 draft: proposed separate `study.yaml` + `models.yaml` files with `pydantic-settings` and `genai-prices` / `models-dev` price-table snapshots. Prices are now taken from `genai-prices` at run time instead (see ADR 0002) and recorded in the manifest; researcher-maintained price tables in config remain rejected.
- Superseded initial v2 flat-config draft (prior to `CollectConfig` finalization): required flat `buttermilk.yaml` and `buttermilk.collect(...)` without locking `CollectConfig` (`LLMEndpoint`, `CorpusConfig`) field schemas, `http_endpoint(..., endpoint_kind="cots" | "rest")` separation, strict single-purpose `${ENV_VAR}` validation, Draft 2020-12 `$schema` export, or the YAML-vs-Python flow boundary.
- Superseded v2 draft (cut 2026-12-10): included a conditional synthesis / divergence-checking recipe across multiple model responses; stochasticity and response-comparison analysis belong strictly inside study repositories.
