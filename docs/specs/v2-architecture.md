# Buttermilk v2.0 Architecture Specification

- **Status**: Target Specification (v2.0, zero backwards compatibility with 0.x)
- **Thesis**: **Buttermilk observes; projects evaluate.**

## HASS Researcher User Stories

### Story: Political-Speech LLM Sweeps

As a political communication researcher sweeping 100,000 parliamentary speeches across multiple candidate models and prompt variants, I want to estimate token costs on a dry run, smoke-test five records end to end, submit provider batch requests with guaranteed per-record attribution, and resume only failed or missing cells after transient errors, so that large sweeps stay within budget without Cartesian re-execution.

### Story: Constitutional Feature Extraction

As a legal scholar extracting structured constitutional clauses and rights citations from historical charters and judgments, I want deterministic document chunking (`chonkie` via `[embed]`), validated Pydantic structured outputs via `pydantic-ai-slim`, and write-once shards keyed to content hashes, so that downstream dbt models and legal analyses cite immutable observations with exact provenance.

### Story: Reference-Labelled Blind Classification

As a computational media researcher testing prompt sensitivity against human-annotated gold labels, I want the corpus loader to strip reference labels prior to `Record` construction while recording `record_hash`, `record_hashes[]`, and `manifest_id` on every prediction, so that prompt inputs remain uncontaminated and all agreement, validity, and statistical scoring run downstream in my study repository.

### Story: COTS and LLM Ensembles

As a content-moderation researcher comparing commercial moderation endpoints or local classifiers alongside foundation models, I want COTS predictors implemented behind a minimal `ObservationProducer` protocol emitting the same `Observation` schema as LLM calls, so that DuckDB/Polars or BigQuery queries and IRR models evaluate human coders, COTS APIs, and LLMs identically.

## System Boundary and Component Architecture

```mermaid
flowchart LR
    Corpus["Study Corpus (Git/DVC/hf:// or GCS)"] --> Loader["Corpus Loader (strips reference labels pre-Record)"]
    Loader --> Runner["Stateless Observation Runner"]
    Config["pydantic-settings + models.yaml + OIDC/Env"] --> Runner
    MCP["MCP (2026-07-28) via pydantic-ai-slim[mcp] (e.g., zotero-mcp)"] -. "Tool calls" .-> Runner
    Runner --> LLM["pydantic-ai-slim direct / model_request_batch + [vertex]/[azure]/[openrouter] BatchProducer"]
    Runner --> Local["[embed] (fastembed + chonkie)"]
    Runner --> COTS["Optional ObservationProducer (COTS/external)"]
    LLM --> Sink["ObservationSink (Local Parquet/DuckDB or [gcp] BigQuery/GCS)"]
    Local --> Sink
    COTS --> Sink
    Runner --> OTel["structlog + Agent.instrument_all() OTel GenAI Spans"]
    Sink --> Study["Study Repo (dbt, Validity Filters, IRR, Stats)"]
```

### In Scope (Buttermilk v2.0)

- Stateless sync and batch LLM observation capture:
  - Direct OpenAI, Anthropic, and Gemini Developer calls and batch jobs via `pydantic_ai.direct` and `pydantic_ai.direct.model_request_batch` (`BatchRequest(custom_id=...)`) / `Model.batch_*`.
  - Thin official-SDK `BatchProducer` adapters for platforms PydanticAI's batch API excludes: Vertex AI multi-provider batch over `gs://` URIs (`[vertex]`/`[gcp]` using `google-genai`), Azure OpenAI batch (`[azure]` using `openai.AzureOpenAI`), and OpenRouter batch via OpenAI-compatible/optional HTTP adapter (`pydantic-ai-slim[openrouter]`). PydanticAI batch excludes Vertex (`gs://` GCS JSONL jobs), Azure (deployment/endpoint `api_version` batches), and OpenRouter (non-standard/separate batch endpoint contracts), so those three routes use intentionally minimal `BatchProducer` adapters sharing Pydantic structured output validation rather than re-inventing custom model abstractions.
- Optional `[embed]` ONNX local embeddings (`fastembed`) and deterministic chunking (`chonkie`), plus `pydantic_ai.Embedder` for API embeddings.
- Minimal optional `ObservationProducer` protocol for COTS/non-LLM predictors (`[evals]`/`[ml-heavy]`).
- Typed configuration via `pydantic-settings`, runtime env/OIDC secret injection, repo YAML model aliases (`hosting_provider`, `serving_region`, explicit researcher generation parameters, operational `concurrency`/`backoff` defaults), and immutable `RunManifest` snapshots enriched from `genai-prices` and `models-dev`.
- Equal first-class storage sinks: local Parquet + DuckDB/Polars shards (`[hf]` `hf://` or Git/DVC versioning) and institutional BigQuery + GCS sinks (`[gcp]` / `[warehouse]` `dlt` connectors).
- Operational diagnostics via `structlog` JSON and native `pydantic_ai` instrumentation (`Agent.instrument_all()` / `InstrumentationSettings`) emitting version-pinned OpenTelemetry GenAI semantic conventions (local JSONL default, optional `[telemetry]` Arize Phoenix or MLflow 3).
- Out-of-process external tool access via `[mcp]` (`pydantic-ai-slim[mcp]`, MCP `2026-07-28`), plus in-repo `examples/study-starter/` workflows and reusable Copier snippets for institutional research-pipeline templates.

### Out of Scope (Zero-Compatibility Cuts from 0.x)

- `litellm`, bespoke `ClientType` routing, `toxicity/` classifier suite, `imagegen`, and duplicated v1 YAML-mapping layers.
- Continuous daemons (`Consumer` queue loops, `SessionManager`, `slackbot`, `recoveryrunner`, continuous API job workers).
- Multi-agent pub/sub orchestration (`Orchestrator`, `GroupchatProcessor`, `HostAgent`, `StructuredLLMHostAgent`, `@message_handler` bus) and `frontend/chat` (`automod`).
- Built-in Zotero sync (`libs/zotero.py`, `rag_zotero`), `selenium`, `gspread`, `themoviedb`, `Hydra`/`OmegaConf` composition, disk-cached `models.json`, hardcoded cloud defaults, `QualScore`/`LLMScorer`, and `weave` stubs.

## Zero-Compat v2 Core Interfaces

Interfaces below are declarative v2.0 contracts. Implementation replaces 0.x modules cleanly without compatibility wrappers for legacy `Agent`/`Orchestrator`/`LiteLLMWrapper` classes.

```python
class ObservationProducer(Protocol):
    """Minimal contract implemented by LLM, embedding, and optional COTS producers."""

    producer_id: str
    producer_kind: Literal["llm", "cots", "embedding"]
    schema_version: str

    async def observe(self, record: Record, manifest: RunManifest) -> Observation: ...


class BatchProducer(ObservationProducer, Protocol):
    """Contract for provider batch execution (model_request_batch or thin SDK adapters)."""

    def build_request(self, record: Record, custom_id: str, manifest: RunManifest) -> BatchRequestItem: ...
    def parse_response(self, response: BatchResponseItem, manifest: RunManifest) -> Observation: ...


class ObservationSink(Protocol):
    """Write-once sink validating schema_version before atomic shard commit."""

    async def write_manifest(self, manifest: RunManifest) -> str: ...
    async def write_batch_index(self, run_id: str, entries: Sequence[BatchIndexEntry]) -> str: ...
    async def write_observations(self, observations: Sequence[Observation]) -> ShardRef: ...
    async def existing_keys(self, query: BackfillKeyFilter) -> set[ObservationKey]: ...
```

### Parameter, Prefix-Caching, and Concurrency Contracts

- **Researcher-Explicit Generation Parameters**: Methodology parameters (`temperature`, `max_tokens`, `top_p`, `seed`, prompt template, output schema) MUST be declared explicitly in study configuration or alias policy before run start and recorded in `RunManifest`. Buttermilk MUST NOT substitute silent numeric defaults at inference time.
- **Prompt-Caching Static Prefix Ordering**: Prompt assembly MUST emit byte-identical static segments (`system instructions`, `codebook / criteria`, and `output JSON schema`) strictly BEFORE per-record variable turns/content so provider prefix caches (explicit `cache_control` breakpoints and implicit prefix matching) remain maximally valid across sweeps.
- **Operational Concurrency and Backoff Profiles**: Unlike methodology parameters, rate-limit `concurrency` (`max_in_flight`) and retry `backoff` (`initial_delay_s`, `max_delay_s`, `max_attempts`) carry explicit per-provider operational defaults overridable in `models.yaml`/runtime settings and recorded in `RunManifest.execution_env`.

## Failure-Prevention Invariants

1. **Unique `custom_id` Batch Attribution (Durable Index)**: Every batch request carries a unique deterministic `custom_id` binding `(run_id, record_id, record_hash, producer_id, prompt_hash, model_alias, repeat_idx)`. Before batch submission, the runner persists the full `custom_id -> identity tuple` mapping to the **durable study sink** (`manifests/batch_index_<run_id>.json` in local storage or GCS `[gcp]`), never ephemeral container disk. Batch ingestion asserts a 1:1 bijection against that durable index and halts before writing shards on duplicate or unrecognized IDs. Missing batch items emit explicit `status="error"` (`error_type="BatchMissingResponse"`) observations and abort with a non-zero exit unless `--allow-partial` is explicitly passed.
2. **Fail-Loud Errors**: Schema validation errors, missing required configuration, failed serialization, or sink commit failures MUST raise immediately. Individual record inference/API failures MUST emit an explicit error `Observation` (`status="error"`, error type, error message, raw payload reference) rather than silently dropping records or coercing null predictions.
3. **Targeted Backfills Without Cartesian Multiplication**: Re-run planning computes a NULL-safe anti-join over `(record_id, record_hash, producer_id, COALESCE(prompt_hash, ''), model_alias, repeat_idx)` against existing valid (`status="ok"`) observations in the target store. Only missing or failed cells execute; adding one model or recovering N failed items never triggers `N_records x N_models x N_prompts x N_repeats`.
4. **Smoke-First Dry-Run Gates**: Every sweep CLI/runner exposes `--dry-run` (validates aliases, schemas, anti-join backfill count, and estimated `genai-prices` / `models-dev` token cost with zero network calls) and `--smoke N` (executes `N` records end-to-end and verifies `Observation` + `RunManifest` persistence before full submission).
5. **Versioned Observation Schemas**: Every `Observation` and `RunManifest` carries explicit SemVer `schema_version`. Sinks validate schema conformance at write time and refuse unversioned payloads or incompatible major versions.

## Observability vs. Research Data Boundary

- **Research Store (Immutable)**: `Observation` shards (Parquet/BigQuery) + `RunManifest` JSON records + durable batch indices are primary scholarly evidence. Write failures abort the run.
- **Operational Telemetry (Ephemeral/Diagnostic)**: `structlog` JSON logs and native `pydantic_ai` instrumentation (`Agent.instrument_all()` / `InstrumentationSettings`) emit version-pinned OpenTelemetry GenAI semantic-convention spans capturing latency, HTTP retries, rate-limit waits, and batch polling states into local JSONL (default) or optional `[telemetry]` Arize Phoenix / MLflow 3 collectors. Disabling telemetry sinks MUST NOT alter `Observation` content, and trace spans MUST NOT serve as the dataset of record.

## Verifiable Acceptance Criteria

1. **Lean Core Dependency Isolation**: Core v2 `pyproject.toml` excludes `litellm`, `hydra-core`, `omegaconf`, `pyzotero`, `fastapi`, `slack-bolt`, `torch`, `transformers`, `dlt`, `fastembed`, `chonkie`, `mcp`, and `traceloop-sdk`.
2. **Dry-Run Pre-Flight**: Running `--dry-run` on a multi-model sweep outputs exact uncompleted cell counts and cost bounds from snapshotted `genai-prices` / `models-dev` metadata while making zero external API calls.
3. **Batch Attribution Integrity**: Injecting a duplicate, unknown, or missing `custom_id` into batch ingestion causes immediate validation failure (or explicit `BatchMissingResponse` error rows + non-zero exit when missing without `--allow-partial`) with zero corrupted Parquet/BigQuery writes.
4. **Backfill Idempotency**: Re-running an already-completed sweep executes zero model calls; deleting 2 observations and switching 1 to `status="error"` executes exactly those 3 cells on backfill.
5. **Blind Reference Isolation & Prefix Stability**: Corpus ingestion strips gold-label columns before `Record` construction, raising immediately if forbidden reference keys appear; prompt serialization places static system/codebook/schema content strictly before per-record variable turns.
