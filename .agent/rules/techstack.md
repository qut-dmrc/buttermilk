# Buttermilk v2.0 Technical Stack

Refer to `docs/specs/v2-architecture.md` and `docs/adr/README.md` for full rationale.

## Adopted v2.0 Stack

- **Runtime & Packaging**: Python `>=3.11` managed with `uv` and locked `uv.lock`, with dev tools in `[dependency-groups]`.
- **LLM & Batch Execution**: `pydantic-ai-slim` (`pydantic_ai.direct`, `pydantic_ai.direct.model_request_batch` / `Model.batch_*` for OpenAI, Anthropic, and Gemini Developer APIs; `[openrouter]` via `pydantic-ai-slim[openrouter]`), paired with thin official-SDK `BatchProducer` adapters for platforms PydanticAI batch excludes (`[vertex]`/`[gcp]` `google-genai` over `gs://` URIs, `[azure]` `openai.AzureOpenAI`, and OpenRouter batch).
- **Optional Embeddings, Chunking & External Predictors**: `[embed]` extra (`fastembed` ONNX embeddings + `chonkie`), `pydantic_ai.Embedder`, and a minimal optional `ObservationProducer` protocol (`[evals]`/`[ml-heavy]`) for COTS or non-LLM scorers.
- **Config & Provenance**: `pydantic-settings`, runtime env/OIDC secret injection, study `models.yaml` aliases (`hosting_provider`, `serving_region`, explicit researcher generation params, operational `concurrency`/`backoff`), and `genai-prices` + `models-dev` snapshotted into immutable `RunManifest` JSON.
- **Data & Storage**: Equal first-class local Parquet + DuckDB/Polars storage (`[hf]` for `hf://`) and `[gcp]` BigQuery/GCS sinks via optional `[warehouse]` (`dlt`) loaders.
- **Observability**: `structlog` JSON operational logs and native `pydantic_ai` instrumentation (`Agent.instrument_all()` / `InstrumentationSettings`) emitting version-pinned OpenTelemetry GenAI semantic conventions (local JSONL default; optional `[telemetry]` Arize Phoenix or MLflow 3).
- **Stateless Execution**: Single-run and shard-step CLI/Python entrypoints runnable locally (`uv run`), on Cloud Run Jobs + Cloud Workflows, via `hf jobs uv run`, or external Prefect 3 Push Work Pools invoking the CLI directly (no in-package Prefect wrapper module).
- **External Tools**: `[mcp]` extra (`pydantic-ai-slim[mcp]`) using PydanticAI's native MCP (`2026-07-28`) client capability directly over `stdio` or Streamable HTTP (no custom wrapper module), connecting external servers such as `zotero-mcp`.
- **Testing & Linting**: `pytest` with `pytest-anyio`, `pydantic_ai` `TestModel`/`FunctionModel` test fakes, `mypy`, `ruff` (CI), and `dprint` (`dprint.json`, local pre-commit).

## Explicit Zero-Compatibility Exclusions

Do not introduce dependencies on or compatibility layers for cut 0.x systems:

- `litellm`, `ClientType` routing, built-in `toxicity/` classifiers, `imagegen`, or duplicated 0.x `batch/` YAML-mapping layers.
- Hydra (`hydra-core`/`omegaconf`), disk-cached `models.json`, hardcoded cloud project defaults, or `weave` stubs.
- Continuous daemons (`Consumer`, `SessionManager`, `slackbot`, `recoveryrunner`), `frontend/chat` (`automod`), or A2A pub/sub orchestration (`Orchestrator`, `HostAgent`, `GroupchatProcessor`).
- Built-in Zotero/scraping/Sheets libraries (`pyzotero`, `selenium`, `gspread`) or project-level evaluators (`QualScore`/`LLMScorer`).
