# Connectors, Configuration, and Study Starter Specification

- **Status**: Target Specification (v2.0)

## Configuration, Secrets, and Model Aliases

### Runtime Config (`pydantic-settings`)

- Configuration loads via `pydantic-settings` from typed environment variables, study configuration files, and CLI overrides, with `extra="forbid"` to fail loudly on unknown keys.
- **No Hydra / OmegaConf**: Recursive YAML `_target_` instantiation and runtime config interpolation magic are removed.
- **No Disk Secret Caching**: Secret Manager payloads are NEVER written to `~/.cache/buttermilk/models/models.json` or any other file on disk. API keys and service tokens enter strictly at runtime via environment variables or OIDC-authenticated Secret Manager lookups kept ephemeral in memory (`[gcp]`).
- **No Hardcoded Cloud Defaults**: Buttermilk ships zero project-specific cloud project IDs, bucket names, dataset IDs, or secret names.

### Study `models.yaml` Collaborator Schema and Parameters

Each study repository defines `models.yaml` locally so any collaborator clones and runs identically with explicit provenance (`hosting_provider`, `serving_region`, and researcher generation parameters):

```yaml
models:
  coder_primary:
    provider_model: openai/gpt-4o-mini
    hosting_provider: openrouter
    serving_region: global
    parameters:
      temperature: 0.0
      max_tokens: 1024
      top_p: 1.0
      seed: 42
    concurrency: 20
    backoff:
      initial_delay_s: 1.0
      max_delay_s: 60.0
      max_attempts: 5

  embed_default:
    provider_model: BAAI/bge-small-en-v1.5
    hosting_provider: local
    serving_region: null
    config:
      chunk_tokens: 512
      chunk_overlap: 64
```

- **Methodological parameters (`temperature`, `max_tokens`, `top_p`, `seed`)**: Omitting declared required parameters triggers pre-flight validation failure unless the alias policy explicitly marks fixed provider constraints.
- **Operational rate limits (`concurrency`, `backoff`)**: Explicit safe per-provider defaults prevent thundering-herd throttling while remaining logged in `RunManifest.execution_env`.
- **Pricing snapshots**: `genai-prices` + `models-dev` resolve token pricing at `RunManifest` creation, requiring an explicit `pricing_override` entry in `models.yaml` if an uncatalogued/self-hosted model lacks price metadata.

### Collaborator Quickstart (Env and OIDC)

1. Sync dependencies: `uv sync --locked` (adding `--extra gcp` when using Secret Manager or BigQuery/GCS).
2. Authenticate credentials ephemerally in runtime environment:
   - Local API keys: copy `.env.example` to `.env` (gitignored) or export provider keys (or `OPENROUTER_API_KEY`).
   - Institutional cloud runs: authenticate via `gcloud auth application-default login` locally or workload OIDC in Cloud Run Jobs, referencing Secret Manager secret names via env vars (`BM_SECRETS_*`), never disk files.
3. Validate configuration and cost bounds before spending tokens: `uv run buttermilk observe --config study.yaml --dry-run`.
4. Run an end-to-end smoke check before scaling: `uv run buttermilk observe --config study.yaml --smoke 5`.

## Equal First-Class Data and Storage Connectors

Buttermilk v2.0 supports single-scholar local workflows and multi-researcher GCP warehouse pipelines as equal first-class paths:

| Connector                         | Role in v2.0                                                                                       | Implementation Basis                                                                            | Packaging                        |
| --------------------------------- | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | -------------------------------- |
| Local Parquet + DuckDB/Polars     | Primary local write-once shards (`observations/`, `manifests/`) and NULL-safe anti-join backfills  | Polars, PyArrow, DuckDB                                                                         | **Core (Default)**               |
| BigQuery + GCS (`[gcp]`)          | Multi-user warehouse tables, GCS Parquet shard/batch-index URIs (`gs://`), and OIDC Secret Manager | `dlt[bigquery]`, `google-cloud-storage`, `google-cloud-bigquery`, `google-cloud-secret-manager` | **Optional `[gcp]` extra**       |
| Warehouse Loaders (`[warehouse]`) | Declarative ingestion and remote destination normalization                                         | `dlt` (`filesystem` / `duckdb` / SQL warehouses)                                                | **Optional `[warehouse]` extra** |
| Hugging Face Datasets (`[hf]`)    | Immutable corpus reads and shard writes on `hf://datasets/...`                                     | `huggingface-hub`, `fsspec`, `hf-transfer`                                                      | **Optional `[hf]` extra**        |

### Sink Guarantees

- Backfill anti-joins execute directly against target storage (DuckDB over local/`hf://` Parquet or BigQuery under `[gcp]`) via `ObservationSink.existing_keys()` prior to inference dispatch.
- Pre-submit batch `custom_id` indices persist to the active durable study sink (local `manifests/` or GCS `gs://...` / BigQuery under `[gcp]`), never container `/tmp`.

## Execution Runners and Serverless Compute

Buttermilk v2.0 ships stateless CLI/Python entrypoints rather than continuous daemons (`Consumer`, `SessionManager`, `slackbot`) or WebSocket servers:

1. **Local Execution**: `uv run buttermilk observe --config study.yaml` (supports `--dry-run`, `--smoke N`, `--limit`, `--shard-index`/`--shard-count`, `--allow-partial`).
2. **Cloud Run Jobs + Cloud Workflows**: Containerized single-shard executions parameterized by shard index and durable GCS/BigQuery sink URI, scaling to zero between sweeps.
3. **Hugging Face Jobs (`hf jobs uv run`)**: Zero-server script execution reading/writing `hf://` Parquet corpora and observation datasets directly using `uv` locked environments.
4. **External Prefect 3 Push Work Pools**: External Prefect deployments invoke the stateless `buttermilk` CLI entrypoint directly on serverless push workers without requiring Prefect wrapper code inside `buttermilk`.

## External Tools and Corpora Boundary (MCP `2026-07-28`)

External interactive data sources and bibliographic tools MUST NOT live inside `buttermilk` core dependencies:

- When the optional `[mcp]` extra (`pydantic-ai-slim[mcp]`) is installed, Buttermilk uses PydanticAI's native **Model Context Protocol (`2026-07-28` specification)** client toolsets directly over configured `stdio` or **Streamable HTTP** transports declared in study config (no custom wrapper layer needed).
- Zotero workflows migrate completely out of core (`libs/zotero.py` removed) to external MCP servers such as `zotero-mcp`, invoked during study corpus preparation or as MCP toolsets bound during `pydantic-ai-slim` runs.
- MCP tool call arguments and outputs observed during a run are hashed and captured in `Observation.output_json` / `RunManifest` metadata so tool-augmented runs remain reproducible.

## Study Starter (`examples/study-starter/`) and Institutional Template Snippets

Rather than publishing a separate single-purpose Copier template repository, `buttermilk` ships:

1. **`examples/study-starter/` inside this repository**: A complete, directly runnable reference study layout for individual scholars.
2. **Reusable Copier module snippets**: Optional `copier` fragments/answers documented alongside `examples/study-starter/` so institutional teams can drop Buttermilk observation capture cleanly into their existing research-pipeline Copier templates.

```text
my-hass-study/
├── pyproject.toml                 # Pins buttermilk>=2.0,<3.0 (plus optional [gcp]/[embed]/[mcp]) + study analytics (dbt, stats)
├── uv.lock                        # Locked environment hashed into RunManifest.uv_lock_hash
├── .env.example                   # Documents required runtime API keys / OIDC env vars (no secrets committed)
├── study.yaml                     # pydantic-settings config (local Parquet or [gcp] GCS/BigQuery sink + optional MCP servers)
├── models.yaml                    # Study model aliases, hosting_provider, serving_region, explicit params, concurrency/backoff
├── prompts/                       # Versioned templates (static system/codebook prefix first) + Pydantic output models
├── corpus/                        # Immutable raw/prepared inputs (Git/DVC/hf:///GCS) + isolated reference_labels (stripped pre-Record)
├── observations/                  # Optional local write-once Parquet shards + manifests/ (or gs:// + BigQuery under [gcp])
├── dbt/                           # Study-owned validity checks, ground-truth joins, aggregation marts
└── analysis/                      # Study-owned IRR, statistical models, figures (Quarto/Marimo/Python)
```

## Verifiable Acceptance Criteria

1. **Zero Secret Persistence**: Running sweeps with env or `[gcp]` OIDC Secret Manager credentials creates zero files under `~/.cache/buttermilk/models/` and writes zero secret values into `RunManifest`, `batch_index`, or `Observation` outputs.
2. **Dual Storage Parity**: Running the same study starter against local Parquet + DuckDB and against `[gcp]` GCS + BigQuery produces schema-identical `Observation` and `RunManifest` records differing only in storage URIs and execution metadata.
3. **MCP Isolation**: Removing Zotero credentials or `[mcp]` does not prevent `buttermilk` installation or core unit tests from passing (`ZOTERO_LIBRARY_ID="0"` CI workarounds eliminated); Zotero access activates only when `[mcp]` and an external `zotero-mcp` server (`stdio` or Streamable HTTP) are configured.
4. **Template & Starter Readiness**: Cloning `examples/study-starter/` runs `--dry-run` and `--smoke 2` cleanly via `uv run` with zero hardcoded cloud defaults.
