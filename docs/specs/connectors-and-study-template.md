# Connectors, Configuration, and Study Starter Specification

- **Status**: Target Specification (v2.0)

## Configuration, Secrets, and Entrypoint

### Python-First Entrypoint and Single Flat `buttermilk.yaml`

- Expose a Python-first entrypoint (`buttermilk.collect(...)`) paired with **one flat Pydantic-validated YAML file (`buttermilk.yaml`, `extra="forbid"`)** exporting a published JSON Schema (`$schema`) for editor autocomplete and standard `${ENV_VAR}` interpolation.
- Fail loudly on unknown keys, unresolved `${ENV_VAR}` placeholders, or missing required parameters.
- **No Multi-File Configs or Hydra**: Never reintroduce bespoke multi-file `study.yaml` + `models.yaml` configs, Hydra/OmegaConf `_target_` runtime composition, or unvalidated config dicts.
- **No Disk Secret Caching**: API keys and service tokens enter strictly at runtime via `${ENV_VAR}` (`os.environ`) or OIDC-authenticated ephemeral tokens kept in memory -- NEVER cached to `~/.cache/buttermilk/models/models.json` or any file on disk.
- **No Hardcoded Cloud Defaults**: Core configuration contains zero project-specific cloud project IDs, bucket names, dataset IDs, or secret names.

### Flat `buttermilk.yaml` and `buttermilk.collect(...)` Design Invariants

Study repositories configure sweeps either directly in Python via `buttermilk.collect(...)` or through one flat `$schema`-validated `buttermilk.yaml` (`extra="forbid"`, targeting the published schema on `dev` once finalized):

- **Flat, strict validation**: Unknown keys, unresolved `${ENV_VAR}` placeholders, and missing required parameters fail loudly at pre-flight (`extra="forbid"`).
- **Multi-endpoint and matrix sweeps**: Configuration supports multiple named endpoints (`endpoint_id`, `model_alias`) across OpenRouter-default `OpenAIAdapter` (`base_url="https://openrouter.ai/api/v1"`, overridable for direct OpenAI-compatible APIs or local `vLLM`/`Ollama`, with optional OpenRouter `provider`/`zdr` routing), COTS moderation APIs, and REST/GraphQL endpoints matching `RunManifest.endpoints`.
- **Researcher-explicit parameters**: Generation parameters (`temperature`, `max_tokens`, `top_p`, `seed`) are declared explicitly by the researcher; operational `concurrency` and `backoff` remain configurable and recorded in `RunManifest`.
- **Blind reference isolation and prefix caching**: `reference_fields` are declared for pre-call stripping (`record_hashes[]`), and static leading system-block `cache_control` ordering is enforced deterministically before per-record variable turns.

### Collaborator Quickstart (Env and OIDC)

- Sync dependencies: `uv sync --locked` (adding `--extra s3`, `--extra gcs`, `--extra otel`, `--extra dlt`, or `--extra mcp` as needed).
- Authenticate credentials ephemerally in runtime environment:
  - Local API keys: copy `.env.example` to `.env` (gitignored) or export `OPENROUTER_API_KEY` / provider keys.
  - Institutional cloud runs: authenticate via `gcloud auth application-default login` locally or workload OIDC in Cloud Run Jobs, passing ephemeral tokens via environment variables, never disk files.
- Validate config schema, `${ENV_VAR}` resolution, `reference_fields` stripping, and prefix ordering before spending tokens: `uv run buttermilk collect --config buttermilk.yaml --dry-run`.
- Run an end-to-end smoke check before scaling: `uv run buttermilk collect --config buttermilk.yaml --smoke 5`.

## Universal `fsspec` JSONL Storage and Thin Plumbing Extras

Buttermilk v2.0 keeps core storage universal and dependency-free of heavy binary data engines (`duckdb`, `polars`, `pyarrow`, `DVC`, hardcoded Parquet):

| Capability                       | Role in v2.0                                                                                       | Implementation Basis                                           | Packaging                   |
| -------------------------------- | -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | --------------------------- |
| Local & Generic `fsspec` JSONL   | Append-only `.jsonl` / `.jsonl.gz` `Observation` envelopes and `RunManifest` JSON                  | `fsspec` (`file://`, `az://`, `hf://`)                         | **Core (Default)**          |
| S3-Compatible Object Storage     | AWS S3, Cloudflare R2, Backblaze B2, and MinIO (`s3://` + `endpoint_url`)                          | `s3fs`                                                         | **Optional `[s3]` extra**   |
| Google Cloud Storage             | GCS JSONL sinks and durable `RunManifest` storage (`gs://`)                                        | `gcsfs`                                                        | **Optional `[gcs]` extra**  |
| OTLP Telemetry Export            | Standard OpenTelemetry span export when `OTEL_EXPORTER_OTLP_ENDPOINT` is configured                | `opentelemetry-sdk` + `opentelemetry-exporter-otlp-proto-http` | **Optional `[otel]` extra** |
| SQL Warehouses & REST Pagination | Declarative loading into SQL warehouses (`raw_response` as `data_type="json"`) and REST pagination | `dlt`                                                          | **Optional `[dlt]` extra**  |
| External Tools (`2026-07-28`)    | Out-of-process MCP servers over `stdio` or Streamable HTTP (e.g., `zotero-mcp`)                    | `mcp`                                                          | **Optional `[mcp]` extra**  |

## Execution Runners and Serverless Compute

Buttermilk v2.0 ships stateless Python (`buttermilk.collect(...)`) and CLI entrypoints rather than continuous daemons (`Consumer`, `SessionManager`, `slackbot`) or WebSocket servers:

- **Local Execution**: `uv run buttermilk collect --config buttermilk.yaml` (supports `--dry-run`, `--smoke N`, `--limit`, `--shard-index`/`--shard-count`).
- **Cloud Run Jobs + Cloud Workflows**: Containerized single-shard executions parameterized by shard index and durable `gs://` or `s3://` sink URI, scaling to zero between sweeps.
- **Hugging Face Jobs (`hf jobs uv run`)**: Zero-server script execution reading/writing `hf://` JSONL corpora and observation datasets directly using `uv` locked environments.
- **External Prefect 3 Push Work Pools**: External Prefect deployments invoke the stateless `buttermilk` CLI or Python entrypoint directly on serverless push workers without requiring Prefect wrapper code inside `buttermilk`.

## External Tools and Corpora Boundary (MCP `2026-07-28`)

External interactive data sources and bibliographic tools MUST NOT live inside `buttermilk` core dependencies:

- When the optional `[mcp]` extra is installed, Buttermilk connects to out-of-process **Model Context Protocol (`2026-07-28` specification)** servers over `stdio` or **Streamable HTTP** transports declared in `buttermilk.yaml`.
- Zotero workflows migrate completely out of core (`libs/zotero.py` removed) to external MCP servers such as `zotero-mcp` invoked during corpus preparation or via `[mcp]`.

## Study Starter (`examples/study-starter/`)

Rather than maintaining cross-repo Copier fragments, `buttermilk` ships a plain, self-contained `examples/study-starter/` directory inside this repository:

```text
examples/study-starter/
├── pyproject.toml                 # Pins buttermilk>=2.0,<3.0 (plus optional [s3]/[gcs]/[otel]/[dlt]/[mcp]) + study analytics
├── uv.lock                        # Locked environment hashed into RunManifest.uv_lock_hash
├── .env.example                   # Documents required runtime API keys / OIDC env vars (no secrets committed)
├── buttermilk.yaml                # Single flat $schema-validated config (extra="forbid")
├── run.py                         # Python-first buttermilk.collect(...) example entrypoint
├── prompts/                       # Versioned templates (static leading system block first) + optional JSON schema
├── corpus/                        # Immutable raw/prepared inputs + isolated reference_fields (stripped pre-call)
├── observations/                  # Append-only .jsonl / .jsonl.gz envelopes + manifests/
├── dbt/                           # Study-owned validity checks, ground-truth joins, aggregation marts
└── analysis/                      # Study-owned IRR, statistical models, figures
```

## Verifiable Acceptance Criteria

- **Zero Secret Persistence**: Running sweeps with env or OIDC credentials creates zero files under `~/.cache/buttermilk/models/` and writes zero secret values into `RunManifest` or `Observation` outputs.
- **Storage Parity**: Running the same study starter against `file://`, `[s3]` (`s3://` + `endpoint_url`), and `[gcs]` (`gs://`) produces identical `Observation` JSONL envelopes and `RunManifest` records differing only in storage URIs.
- **MCP Isolation**: Removing Zotero credentials or `[mcp]` does not prevent `buttermilk` installation or core unit tests from passing (`ZOTERO_LIBRARY_ID="0"` CI workarounds eliminated); Zotero access activates only when `[mcp]` and an external `zotero-mcp` server are configured.
- **Starter Readiness**: Copying `examples/study-starter/` runs `--dry-run` and `--smoke 2` cleanly via `uv run` with zero hardcoded cloud defaults.
