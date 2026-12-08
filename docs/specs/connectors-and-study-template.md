# Connectors, Configuration, and Study Template Specification

**Status**: Target Specification (v2.0)

## 1. Configuration, Secrets, and Model Aliases

### 1.1 Runtime Config (`pydantic-settings`)

- Configuration loads via `pydantic-settings` from typed environment variables, study `pyproject.toml`/YAML settings, and CLI overrides—with `extra="forbid"` to fail loudly on unknown keys.
- **No Hydra / OmegaConf**: Recursive YAML `_target_` instantiation and runtime config interpolation magic are removed.
- **No Disk Secret Caching**: Secret Manager payloads are NEVER written to `~/.cache/buttermilk/models/models.json` or any other disk cache. API keys and service tokens enter strictly at runtime via environment variables or OIDC-authenticated Secret Manager lookups kept ephemeral in memory.
- **No Hardcoded Cloud Defaults**: Buttermilk ships zero project-specific cloud project IDs, bucket names, dataset IDs, or secret names.

### 1.2 Study `models.yaml` and Explicit Parameters

Researchers declare model aliases locally inside each study repository (e.g., `config/models.yaml`) and bind explicit methodological parameters per alias or sweep:

- `model_alias`: Researcher-defined stable study label (e.g., `coder_primary`, `baseline_open`).
- `provider_model`: Full `pydantic-ai-slim` provider/model identifier (e.g., OpenAI-compatible gateway, OpenRouter slug, or direct provider supported by `pydantic-ai-slim`).
- `parameters`: Explicit `temperature`, `max_tokens`, `top_p`, and `seed` (when supported). Omitting required methodological fields triggers pre-flight validation failure unless the study schema explicitly documents provider-fixed constraints (e.g., reasoning-only parameters).
- `pricing`: Auto-resolved at manifest creation via `genai-prices` and `models.dev`, failing loudly or requiring an explicit researcher override in `models.yaml` if an uncatalogued/self-hosted model lacks price metadata.

## 2. Data & Storage Connectors (`dlt` / DuckDB / Polars)

| Connector               | Role in v2.0                                                               | Implementation Basis                                    | Required vs Optional        |
| ----------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | --------------------------- |
| Local Parquet Shards    | Primary write-once output store (`observations/`, `manifests/`)            | Polars / PyArrow schema validation                      | **Required (Default)**      |
| DuckDB Analytical Views | Local ad-hoc backfill anti-joins & study exploration                       | DuckDB querying local or `hf://` Parquet                | **Required (Default)**      |
| `dlt` Pipelines         | Declarative ingestion from corpora & optional loading to remote warehouses | `dlt` (`filesystem` / `duckdb` / optional `bigquery`)   | **Required for connectors** |
| Dataset Versioning      | Immutable corpus & shard publication                                       | Git/DVC or Hugging Face Hub (`hf://datasets/...`)       | Study choice                |
| BigQuery / GCS          | Remote analytical sink for large multi-project teams                       | Optional extra (`buttermilk[gcp]`) loaded via `dlt`/GCS | **Optional extra**          |

### Sink Guarantees

- Backfill anti-joins execute directly against Parquet/DuckDB (or optional remote destination) via `ObservationSink.existing_keys()` prior to inference dispatch.
- `dlt` normalizers preserve exact `RunManifest` JSON and typed `Observation` columns without implicit column coercion.

## 3. Execution Runners & Serverless Compute

Buttermilk v2.0 ships stateless CLI/Python entrypoints rather than continuous daemons (`Consumer`, `SessionManager`, `slackbot`) or WebSocket servers:

1. **Local Execution**: `uv run buttermilk observe --config ...` (supports `--dry-run`, `--smoke N`, `--limit`, `--shard-index`/`--shard-count`).
2. **Cloud Run Jobs + Cloud Workflows**: Containerized single-shard executions parameterized by shard index and manifest URI, scaling to zero between sweeps.
3. **Hugging Face Jobs (`hf jobs uv run`)**: Zero-server script execution reading/writing `hf://` Parquet corpora and observation datasets directly using `uv` inline or locked environments.
4. **Prefect 3 Push Work Pools (Optional)**: Lightweight orchestration wrapper for researchers wanting scheduled sweeps or retry tracking across Cloud Run / serverless push workers without hosting a Buttermilk worker daemon.

### Required Pre-Flight Gates

- `--dry-run`: Resolves settings, loads aliases and pricing snapshots, validates MCP connectivity (if configured), queries existing shard keys, prints planned cell count vs skipped backfill count and estimated USD upper bound, and exits `0` without calling model APIs.
- `--smoke N`: Executes `N` records synchronously, writes a tagged smoke shard + manifest, verifies Parquet schema and OTel/JSONL emission, and exits cleanly before researchers authorize full batch runs.

## 4. External Tools & Corpora Boundary (MCP `2026-07-28`)

External interactive data sources and bibliographic tools (such as Zotero libraries, archival search APIs, or scraping gateways) MUST NOT live inside `buttermilk` core dependencies.

- Buttermilk provides a lightweight MCP client conforming to the **Model Context Protocol (`2026-07-28` specification)** supporting configured `stdio` or authenticated HTTP/SSE tool servers declared in study config.
- Zotero workflows migrate completely out of core (`libs/zotero.py` removed) to external MCP servers such as `zotero-mcp`, invoked either during corpus extraction scripts in the study repository or as declared MCP tools bound during `pydantic-ai-slim` runs.
- MCP tool call arguments and results emitted during an observation run are hashed and recorded inside `Observation.output_json` / `RunManifest` metadata so tool-augmented runs remain reproducible.

## 5. `uv` + Copier Study Repository Template

Every HASS research project initializes from a companion Copier template (`uv init` + `copier copy`) enforcing strict separation between observation capture and downstream evaluation:

```text
my-hass-study/
├── pyproject.toml                 # Pins buttermilk>=2.0,<3.0 + study analytics deps (dbt, statsmodels, etc.)
├── uv.lock                        # Locked environment hashed into RunManifest.uv_lock_hash
├── study.yaml                     # pydantic-settings config + explicit MCP server declarations (e.g., zotero-mcp)
├── models.yaml                    # Study model aliases + explicit generation parameters
├── prompts/                       # Versioned templates + Pydantic output models
├── corpus/                        # Immutable raw/prepared inputs (Git/DVC or hf:// pointers) + human labels (isolated)
├── observations/                  # Write-once Buttermilk Parquet shards + manifests/
├── dbt/                           # Study-owned validity checks, ground-truth joins, aggregation marts
├── analysis/                      # Study-owned IRR, statistical models, figures (Quarto/Marimo/Python)
└── scripts/
    └── observe.py                 # Stateless entrypoint calling Buttermilk sync/batch runners
```

## 6. Verifiable Acceptance Criteria

1. **Zero Secret Persistence**: Running a full sweep with OIDC/env Secret Manager credentials creates zero files under `~/.cache/buttermilk/models/` and writes zero secret values into `RunManifest` or Parquet shards.
2. **Local-First Execution**: A newly scaffolded Copier study repository runs `--dry-run` and a `--smoke 2` local observation sweep via `uv run` producing valid DuckDB-queryable Parquet shards with zero GCP credentials or cloud services configured.
3. **MCP Isolation**: Removing Zotero credentials or external corpus packages does not prevent `buttermilk` installation or unit tests from running (`ZOTERO_LIBRARY_ID="0"` workarounds eliminated); Zotero access succeeds only when a study explicitly configures an external `zotero-mcp` server.
4. **Portable Serverless Parity**: Running identical shard flags locally (`uv run`) and inside a Cloud Run Job or `hf jobs uv run` produces schema-identical Parquet shards differing only in `RunManifest.execution_env`, `run_id`, and timestamps.
