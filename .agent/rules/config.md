# Configuration, Secrets, and Provenance Rules

## Python-First Entrypoint and Single Flat YAML

- Expose a Python-first entrypoint (`buttermilk.collect(...)`) paired with one flat Pydantic-validated YAML file (`buttermilk.yaml`, `extra="forbid"`) exporting a published JSON Schema (`$schema`) for editor autocomplete and standard `${ENV_VAR}` interpolation.
- Fail loudly on unknown fields, unresolved `${ENV_VAR}` placeholders, or missing required parameters.
- Never reintroduce bespoke multi-file `study.yaml` + `models.yaml` configs, Hydra/OmegaConf `_target_` runtime composition, or manual unvalidated configuration dictionaries.

## Ephemeral Secrets (No Disk Cache)

- Load API keys and credentials at runtime exclusively from environment variables (`${ENV_VAR}` / `os.environ`) or OIDC-authenticated ephemeral tokens kept in memory.
- Never cache secrets, tokens, or model registries to `~/.cache/buttermilk/models/models.json` or any other file on disk.
- Keep core library configuration free of project-specific cloud project IDs, bucket names, dataset IDs, and secret names.

## Adapter Defaults, Prefix Ordering, and Run Manifests

- Default built-in LLM/omnimodal/embedding calls to one thin OpenAI-compatible `httpx` adapter with `base_url` set to OpenRouter (`https://openrouter.ai/api/v1`, overridable for direct OpenAI-compatible APIs or local vLLM/Ollama), supporting OpenRouter `provider` and `zdr` routing, explicit researcher generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`), and operational `concurrency`/`backoff` settings.
- Snapshot resolved endpoint/adapter settings, `reference_fields`, request/template provenance hashes, and git/lockfile SHAs into an immutable `RunManifest` alongside the durable `.jsonl` / `.jsonl.gz` sink at run start.
- Assemble static prompt prefix content (a single leading system block containing instructions, criteria/codebook, output schema, and Anthropic `cache_control` breakpoints) deterministically before per-record variable turns so provider prefix caching hits reliably.
- Never serialize API keys, bearer tokens, or secret material into `RunManifest` or `Observation` outputs.
- Require `--dry-run` validation (config schema, `${ENV_VAR}` resolution, `reference_fields` stripping, and prefix ordering with zero network calls) and `--smoke` checks before full collection sweeps.
