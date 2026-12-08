# Buttermilk v2.0 Technical Stack

Refer to `docs/specs/v2-architecture.md` and `docs/adr/README.md` for full rationale.

## Adopted v2.0 Stack

- **Runtime & Packaging**: Python managed with `uv` and locked `uv.lock`.
- **LLM & Batch Execution**: `pydantic-ai-slim` (`pydantic_ai.direct`, `BatchModelRequests`, `Embedder`, OpenRouter/OpenAI-compatible routing) for typed structured outputs.
- **Embeddings, Chunking & External Predictors**: `fastembed` (ONNX) and `chonkie`, plus a minimal optional `ObservationProducer` protocol for COTS or non-LLM scorers.
- **Configuration & Provenance**: `pydantic-settings`, runtime env/OIDC secret injection, study `models.yaml` aliases, and `genai-prices`/`models.dev` snapshotted into immutable `RunManifest` JSON.
- **Data & Storage**: `dlt`, DuckDB, and Polars writing immutable schema-versioned Parquet shards (`hf://` or Git/DVC versioning; BigQuery/GCS optional extras only).
- **Observability**: `structlog` JSON operational logs and version-pinned OpenTelemetry GenAI semantic conventions (local JSONL default; optional Arize Phoenix or MLflow 3).
- **Stateless Execution**: Single-run and shard-step CLI/Python entrypoints runnable locally (`uv run`), on Cloud Run Jobs + Cloud Workflows, via `hf jobs uv run`, or optional Prefect 3 Push Work Pools.
- **External Tools**: Model Context Protocol (`2026-07-28`) client boundary connecting out-of-process tool servers (e.g., `zotero-mcp`).
- **Testing & Linting**: `pytest` with `pytest-anyio`, `ruff`, and `dprint` (`dprint.json`).

## Explicit Zero-Compatibility Exclusions

Do not introduce dependencies on or compatibility layers for cut 0.x systems:

- `litellm`, bespoke vendor HTTP/SDK wrappers, built-in `toxicity/` classifiers, `imagegen`, or duplicated `batch/` vendor managers.
- Hydra (`hydra-core`/`omegaconf`), disk-cached `models.json`, hardcoded cloud project defaults, or `weave` stubs.
- Continuous daemons (`Consumer`, `SessionManager`, `slackbot`, `recoveryrunner`), `frontend/chat` (`automod`), or A2A pub/sub orchestration (`Orchestrator`, `HostAgent`, `GroupchatProcessor`).
- Built-in Zotero/scraping/Sheets libraries (`pyzotero`, `selenium`, `gspread`) or project-level evaluators (`QualScore`/`LLMScorer`).
