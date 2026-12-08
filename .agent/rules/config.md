# Configuration, Secrets, and Provenance Rules

## Configuration via `pydantic-settings`

- Validate all runtime settings with Pydantic (`extra="forbid"`) using `pydantic-settings` from typed environment variables, study configuration files, and CLI flags.
- Fail loudly on unknown fields or missing required parameters.
- Never reintroduce Hydra/OmegaConf `_target_` runtime composition or manual unvalidated configuration dictionaries.

## Ephemeral Secrets (No Disk Cache)

- Load API keys and credentials at runtime exclusively from environment variables or OIDC-authenticated Secret Manager injection (`[gcp]`) kept in memory.
- Never cache Secret Manager payloads or credentials to `~/.cache/buttermilk/models/models.json` or any other file on disk.
- Keep core library configuration free of project-specific cloud project IDs, bucket names, dataset IDs, and secret names.

## Study Model Aliases, Prefix Ordering, and Run Manifests

- Map researcher-facing aliases (such as `coder_primary` or `embed_default`) in study `models.yaml` to pinned provider model identifiers, `hosting_provider`, `serving_region`, explicit generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`), and operational `concurrency`/`backoff` settings.
- Snapshot resolved alias specs, prompt template hashes, git/lockfile SHAs, and `genai-prices` + `models-dev` metadata into an immutable `RunManifest` in the durable study sink (local or `[gcp]` GCS/BigQuery) at run start.
- Assemble static prompt prefix content (system instructions, codebook/criteria, output schema) deterministically before per-record variable turns so provider prefix caching hits reliably.
- Persist the pre-submit `custom_id` batch index to the durable study sink before submitting batches, never to ephemeral local container disk.
- Never serialize API keys, bearer tokens, or secret material into `RunManifest`, `batch_index`, or `Observation` outputs.
- Require `--dry-run` validation (alias resolution, cost bounds, and NULL-safe backfill cell count with zero network calls) and `--smoke` checks before full batch sweeps.
