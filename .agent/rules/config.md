# Configuration, Secrets, and Provenance Rules

## Configuration via `pydantic-settings`

- Validate all runtime settings with Pydantic (`extra="forbid"`) using `pydantic-settings` from typed environment variables, study configuration files, and CLI flags.
- Fail loudly on unknown fields or missing required parameters.
- Never reintroduce Hydra/OmegaConf `_target_` runtime composition or manual unvalidated configuration dictionaries.

## Ephemeral Secrets (No Disk Cache)

- Load API keys and credentials at runtime exclusively from environment variables or OIDC-authenticated Secret Manager injection kept in memory.
- Never cache Secret Manager payloads or credentials to `~/.cache/buttermilk/models/models.json` or any other file on disk.
- Keep core library configuration free of project-specific cloud project IDs, bucket names, dataset IDs, and secret names.

## Study Model Aliases and Run Manifests

- Map researcher-facing aliases (such as `coder_primary` or `baseline_fast`) to pinned provider model identifiers and explicit generation parameters inside each study repository's `models.yaml`.
- Snapshot resolved model identifiers, explicit generation parameters, prompt template hashes, git/lockfile SHAs, and `genai-prices`/`models.dev` pricing metadata into an immutable `RunManifest` at run start.
- Never log or serialize API keys, bearer tokens, or secret material into `RunManifest` or `Observation` outputs.
- Require `--dry-run` validation (alias resolution, cost bounds, and backfill key count with zero network calls) and `--smoke` checks before full batch sweeps.
