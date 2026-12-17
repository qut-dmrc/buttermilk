# Buttermilk v2.0 Technical Stack

## Adopted v2.0 Stack

- **Runtime & Packaging**: Python `>=3.11` managed with `uv` and locked `uv.lock`, with dev tools in `[dependency-groups]`.
- **Unified Observable API Wrapper**: One generic `httpx` Observable API Wrapper covering LLM/omnimodal endpoints, external COTS moderation APIs, and REST/GraphQL data sources, persisting untouched wire `raw_response` JSON, `record_hashes[]` (SHA-256 after stripping `reference_fields`), request/template provenance hashes, and an immutable `RunManifest`.
- **OpenRouter-Default LLM Adapter**: One thin OpenAI-compatible `httpx` adapter for built-in LLM/omnimodal/embedding calls defaulting `base_url` to OpenRouter (`https://openrouter.ai/api/v1`, overridable for direct OpenAI-compatible APIs or local vLLM/Ollama), supporting OpenRouter `provider`/`zdr` routing and single leading system-block prefix caching with Anthropic `cache_control` breakpoints. Optional structured JSON-schema validation and LLM usage/cost surfacing never strip or mutate `raw_response`.
- **Token Counts & Costs**: `genai-prices` reads `usage`, matches the model and prices it; buttermilk adds only what it does not do (ADR 0002). No price tables in buttermilk or in study config.
- **Config & Provenance**: Python-first `buttermilk.collect(...)` paired with one flat Pydantic-validated `buttermilk.yaml` (`extra="forbid"`), published JSON Schema (`$schema`), standard `${ENV_VAR}` interpolation, and ephemeral env/OIDC secrets (zero disk secret caches).
- **Universal Storage & Optional `[dlt]`**: Core writes append-only `.jsonl` / `.jsonl.gz` observation envelopes via `fsspec` (local `file://`, `s3://` + `endpoint_url` for S3/Cloudflare R2/B2/MinIO via `[s3]`, `gs://` via `[gcs]`, `az://`, `hf://`). Keep `[dlt]` (with `raw_response` typed as `data_type="json"`) as a thin optional extra for SQL warehouses and declarative REST pagination.
- **Observability**: Core depends only on `opentelemetry-api` + `structlog` JSON logging, exporting standard OTLP spans to any collector when optional `[otel]` and `OTEL_EXPORTER_OTLP_ENDPOINT` are configured.
- **Stateless Execution**: Live async/streaming execution via Python (`buttermilk.collect(...)`) and CLI entrypoints runnable locally (`uv run`), on Cloud Run Jobs + Cloud Workflows, via `hf jobs uv run`, or external Prefect 3 Push Work Pools invoking the CLI directly.
- **External Tools**: Optional `[mcp]` extra for out-of-process MCP (`2026-07-28`) servers over `stdio` or Streamable HTTP.
- **Testing & Linting**: `pytest` with `pytest-anyio`, `httpx.MockTransport` / boundary fakes, `mypy`, `ruff` (CI), and `dprint` (`dprint.json`, local pre-commit).

## Explicit Zero-Compatibility Exclusions & Deferrals

Do not introduce dependencies on or compatibility layers for cut 0.x systems or excluded stacks:

- `pydantic-ai-slim` (`TestModel`/`FunctionModel`, `Agent.instrument_all()`, `InstrumentationSettings`), `models-dev`, vendor SDK matrices (`google-genai`, `openai.AzureOpenAI`), `litellm`, and `ClientType` routing.
- All Batch APIs (`BatchProducer`, `batch_index`, and `custom_id` batch bijection rules) are deferred out of v2.0; v2.0 ships live async/streaming execution and prompt caching first.
- Heavy core data/compute dependencies (`duckdb`, `polars`, `pyarrow`, hardcoded Parquet) and heavy/vendor extras (`[ml-heavy]`, `[evals]`, `[vertex]`, `[azure]`, `[duckdb]`, `[polars]`).
- Hydra (`hydra-core`/`omegaconf`), multi-file `study.yaml` + `models.yaml`, disk-cached `models.json`, hardcoded cloud project defaults, or `weave` stubs.
- Continuous daemons (`Consumer`, `SessionManager`, `slackbot`, `recoveryrunner`), `frontend/chat` (`automod`), A2A pub/sub orchestration (`Orchestrator`, `HostAgent`, `GroupchatProcessor`), built-in `toxicity/`/`imagegen`/`pyzotero`/`selenium`/`gspread`, or project-level evaluators (`QualScore`/`LLMScorer`).
