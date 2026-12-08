# Buttermilk v2.0 Architecture Specification

- **Status**: Target Specification (v2.0, zero backwards compatibility with v1)
- **Thesis**: **Buttermilk observes; projects evaluate.**

## 1. HASS Researcher User Stories

### Story 1: Political-Speech LLM Sweeps

As a political communication researcher sweeping 100,000 parliamentary speeches across multiple candidate models and prompt variants, I want to estimate token costs on a dry run, smoke-test five records end to end, submit provider batch requests with guaranteed per-record attribution, and resume only failed or missing cells after transient errors, so that large sweeps stay within budget without Cartesian re-execution.

### Story 2: Constitutional Feature Extraction

As a legal scholar extracting structured constitutional clauses and rights citations from historical charters and judgments, I want deterministic document chunking (`chonkie`), validated Pydantic structured outputs via `pydantic-ai-slim`, and write-once Parquet shards keyed to content hashes, so that downstream dbt models and legal analyses cite immutable observations with exact provenance.

### Story 3: Reference-Labelled Blind Classification

As a computational media researcher testing prompt sensitivity against human-annotated gold labels, I want the observation runner to strip or isolate reference labels from prompt assembly while recording `record_hash` and `manifest_id` on every prediction, so that prompt inputs remain uncontaminated and all agreement, validity, and statistical scoring run downstream in my study repository.

### Story 4: COTS and LLM Ensembles

As a content-moderation researcher comparing commercial moderation endpoints or local classifiers alongside foundation models, I want COTS predictors implemented behind a minimal `ObservationProducer` protocol emitting the same `Observation` schema as LLM calls, so that DuckDB/Polars queries and IRR models evaluate human coders, COTS APIs, and LLMs identically.

## 2. System Boundary and Component Architecture

```mermaid
flowchart LR
    Corpus["Study Corpus (Git/DVC/hf://)"] --> Runner["Stateless Observation Runner"]
    Config["pydantic-settings + models.yaml + OIDC/Env"] --> Runner
    MCP["MCP (2026-07-28) Servers (e.g., zotero-mcp)"] -. "Tool calls" .-> Runner
    Runner --> LLM["pydantic-ai-slim (direct / BatchModelRequests / Embedder)"]
    Runner --> Local["fastembed + chonkie"]
    Runner --> COTS["Optional ObservationProducer (COTS/external)"]
    LLM --> Sink["dlt / DuckDB / Polars Parquet Sink"]
    Local --> Sink
    COTS --> Sink
    Runner --> OTel["structlog + OTel GenAI Operational Spans"]
    Sink --> Study["Study Repo (dbt, Validity Filters, IRR, Stats)"]
```

### In Scope (Buttermilk v2.0)

- Stateless sync and batch observation capture (`pydantic-ai-slim`: `pydantic_ai.direct`, `BatchModelRequests`, `Embedder`, OpenRouter/OpenAI-compatible routing).
- Local ONNX embeddings (`fastembed`) and deterministic text chunking (`chonkie`).
- Minimal optional `ObservationProducer` protocol for COTS/non-LLM predictors.
- Typed configuration via `pydantic-settings`, runtime env/OIDC secret injection, repo YAML model aliases, and immutable `RunManifest` snapshots enriched from `genai-prices` and `models.dev`.
- Write-once Parquet `Observation` and JSON `RunManifest` persistence via `dlt`, DuckDB, and Polars (`hf://` or Git/DVC versioning; BigQuery/GCS optional extras).
- Operational diagnostics via `structlog` JSON and version-pinned OpenTelemetry GenAI semantic conventions (local JSONL default, optional Arize Phoenix or MLflow 3).
- Out-of-process external tool access via an MCP (`2026-07-28`) client boundary.
- `uv` + Copier study template scaffolding downstream research repositories.

### Out of Scope (Zero-Compatibility Cuts from v1)

- `litellm`, bespoke multi-provider REST/SDK wrappers, `toxicity/` classifier suite, `imagegen`, and duplicated batch provider managers.
- Continuous daemons (`Consumer` queue loops, `SessionManager`, `slackbot`, `recoveryrunner`, continuous API job workers).
- Multi-agent pub/sub orchestration (`Orchestrator`, `GroupchatProcessor`, `HostAgent`, `StructuredLLMHostAgent`, `@message_handler` bus) and `frontend/chat` (`automod`).
- Built-in Zotero sync (`libs/zotero.py`, `rag_zotero`), `selenium`, `gspread`, `themoviedb`, `Hydra`/`OmegaConf` composition, disk-cached `models.json`, hardcoded cloud defaults, `QualScore`/`LLMScorer`, and `weave` stubs.

## 3. Zero-Compat v2 Core Interfaces

Interfaces below are declarative v2.0 contracts. Implementation breaks cleanly from v1 modules without aliases or translation shims.

```python
class ObservationProducer(Protocol):
    """Minimal contract implemented by LLM, embedding, and optional COTS producers."""

    producer_id: str
    producer_kind: Literal["llm", "cots", "embedding"]
    schema_version: str

    async def observe(self, record: Record, manifest: RunManifest) -> Observation: ...


class BatchProducer(ObservationProducer, Protocol):
    """Optional extension for asynchronous provider batch APIs via BatchModelRequests."""

    def build_request(self, record: Record, custom_id: str, manifest: RunManifest) -> BatchRequestItem: ...
    def parse_response(self, response: BatchResponseItem, manifest: RunManifest) -> Observation: ...


class ObservationSink(Protocol):
    """Write-once sink validating schema_version before atomic shard commit."""

    async def write_manifest(self, manifest: RunManifest) -> str: ...
    async def write_observations(self, observations: Sequence[Observation]) -> ShardRef: ...
    async def existing_keys(self, query: BackfillKeyFilter) -> set[ObservationKey]: ...
```

### Generation Parameter Contract

Research methodology parameters (`temperature`, `max_tokens`, `top_p`, `seed`, prompt template, output schema) MUST be resolved from study configuration or model-alias policy before run start and serialized into `RunManifest`. Buttermilk MUST NOT substitute silent numeric defaults at inference time.

## 4. Failure-Prevention Invariants

1. **Unique `custom_id` Batch Attribution**: Every batch request carries a unique deterministic `custom_id` binding `(run_id, record_id, record_hash, producer_id, prompt_hash, repeat_idx)`. Batch response ingestion MUST assert a 1:1 bijection against submitted `custom_id` values and halt loudly on missing, duplicate, or unrecognized IDs before committing shards.
2. **Fail-Loud Errors**: Schema validation errors, missing required configuration, failed serialization, or sink commit failures MUST raise immediately. Individual record inference/API failures MUST emit an explicit error `Observation` (`status="error"`, error type, error message, raw payload reference) rather than silently dropping records or coercing null predictions.
3. **Targeted Backfills Without Cartesian Multiplication**: Re-run planning computes an anti-join over `(record_id, record_hash, producer_id, prompt_hash, model_alias, repeat_idx)` against existing valid (`status="ok"`) observations in the target store. Only missing or failed cells execute; adding one model or recovering N failed items never triggers `N_records x N_models x N_prompts x N_repeats`.
4. **Smoke-First Dry-Run Gates**: Every sweep CLI/runner exposes `--dry-run` (validates aliases, schemas, anti-join backfill count, and estimated `genai-prices`/`models.dev` token cost with zero network calls) and `--smoke N` (executes `N` records end-to-end and verifies Parquet + `RunManifest` serialization before full submission).
5. **Versioned Observation Schemas**: Every `Observation` and `RunManifest` carries explicit SemVer `schema_version`. Sinks validate schema conformance at write time and refuse unversioned payloads or incompatible major versions.

## 5. Observability vs. Research Data Boundary

- **Research Store (Immutable)**: `Observation` Parquet shards + `RunManifest` JSON records are primary scholarly evidence. Write failures abort the run.
- **Operational Telemetry (Ephemeral/Diagnostic)**: `structlog` JSON logs and version-pinned OpenTelemetry GenAI semantic-convention spans record latency, HTTP retries, rate-limit waits, and batch polling states into local JSONL (default) or optional Arize Phoenix / MLflow 3 collectors. Disabling telemetry sinks MUST NOT alter `Observation` content, and trace spans MUST NOT serve as the dataset of record.

## 6. Verifiable Acceptance Criteria

1. **Zero v1 Runtime Leakage**: Core v2 package dependencies exclude `litellm`, `hydra-core`, `omegaconf`, `pyzotero`, `fastapi`, `slack-bolt`, `torch`, `transformers`, and `traceloop-sdk`.
2. **Dry-Run Pre-Flight**: Running `--dry-run` on a multi-model sweep outputs exact uncompleted cell counts and cost bounds from snapshotted `genai-prices`/`models.dev` data while making zero external API calls.
3. **Batch Attribution Integrity**: Injecting a duplicate or unknown `custom_id` into batch ingestion causes immediate validation failure with zero partial Parquet shard writes.
4. **Backfill Idempotency**: Re-running an already-completed sweep executes zero model calls; deleting 3 observations or switching 1 to `status="error"` executes exactly those 3 cells on backfill.
5. **Blind Reference Isolation**: When a `Record` carries downstream `reference_label` metadata, prompt rendering tests verify reference values are excluded from `pydantic-ai-slim` message payloads.
