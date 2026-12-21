# Buttermilk v2.0 Architecture Specification

- **Status**: Target Specification (v2.0, zero backwards compatibility with 0.x)
- **Thesis**: **Buttermilk observes; projects evaluate.**

## HASS Researcher User Stories

### Story: Political-Speech LLM Sweeps

As a political communication researcher sweeping 100,000 parliamentary speeches across multiple candidate models and prompt variants, I want to validate my config and `reference_fields` stripping on a `--dry-run`, smoke-test five records end to end, run live async/streaming requests with deterministic leading-system-block prefix caching, and resume only failed or missing cells after transient errors, so that large sweeps stay within budget without Cartesian re-execution.

### Story: Constitutional Feature Extraction

As a legal scholar extracting structured constitutional clauses and rights citations from historical charters and judgments, I want to call an OpenRouter-default OpenAI-compatible `httpx` adapter (`OpenAIAdapter`) with optional JSON-schema validation, persist untouched wire `raw_response` JSON alongside `record_hashes[]` in append-only `.jsonl.gz` files via `fsspec`, and load results into downstream dbt/SQL models, so that legal analyses cite immutable observations with exact provenance.

### Story: Reference-Labelled Blind Classification

As a computational media researcher testing prompt sensitivity against human-annotated gold labels, I want input preparation to strip configured `reference_fields` prior to call execution (failing loudly if forbidden keys leak) while recording `record_hashes[]` and `manifest_id` on every prediction, so that prompt inputs remain uncontaminated and all agreement, validity, and statistical scoring run downstream in my study repository.

### Story: COTS and REST/GraphQL Observation Sweeps

As a content-moderation researcher comparing commercial moderation endpoints or external REST/GraphQL data sources alongside foundation models, I want every API call routed through the same generic `httpx` Observable API Wrapper (`ObservableWrapper`) emitting the same verbatim `raw_response` JSONL `Observation` envelope as LLM calls, so that downstream SQL/dbt queries and IRR models evaluate human coders, COTS APIs, and LLMs identically.

## System Boundary and Component Architecture

```mermaid
flowchart LR
    Corpus["Study Corpus (file://, s3://, gs://, hf://)"] --> Loader["Input Prep (strips reference_fields pre-call)"]
    Loader --> Runner["Stateless Async/Streaming Runner (buttermilk.collect)"]
    Config["buttermilk.yaml ($schema, extra=forbid) + Env/OIDC"] --> Runner
    Runner --> Wrapper["Generic httpx ObservableWrapper"]
    Wrapper --> LLM["OpenAIAdapter (OpenRouter default, prefix caching)"]
    Wrapper --> COTS["COTS Moderation & REST/GraphQL APIs"]
    LLM --> Sink["ObservationSink (fsspec JSONL / .jsonl.gz)"]
    COTS --> Sink
    Runner --> OTel["structlog JSON + opentelemetry-api ([otel] OTLP)"]
    Sink --> Study["Study Repo (dbt, Validity, IRR, Stats)"]
```

### In Scope (Buttermilk v2.0)

- **Unified Generic `httpx` Observable API Wrapper (`ObservableWrapper`)**: One generic `httpx` wrapper across LLM/omnimodal endpoints, external COTS moderation APIs, and REST/GraphQL data sources, persisting `record_hashes[]` (SHA-256 after stripping `reference_fields`), request/template provenance hashes, untouched wire `raw_response` JSON, optional structured JSON-schema validation, optional LLM usage/cost surfacing, and explicit errors.
- **OpenRouter-Default OpenAI-Compatible LLM Adapter (`OpenAIAdapter`)**: One thin OpenAI-compatible `httpx` adapter defaulting `base_url` to OpenRouter (`https://openrouter.ai/api/v1`, overridable for direct OpenAI-compatible APIs or local `vLLM`/`Ollama`), emitting OpenRouter `provider` and `zdr` routing strictly when `base_url` targets OpenRouter and gating Anthropic `cache_control` breakpoints by model/route capability and token floor. Optional structured JSON-schema validation and usage/cost surfacing never strip or mutate `raw_response`.
- **Live Async/Streaming First (Batch Deferred)**: v2.0 ships live async/streaming execution and 90% prefix caching; all asynchronous Batch APIs (`BatchProducer`, `batch_index`, `custom_id` batch bijection) are deferred out of v2.0.
- **Python-First Entrypoint and Single Flat Config**: `buttermilk.collect(...)` paired with one flat `$schema`-validated `buttermilk.yaml` (`extra="forbid"`, `${ENV_VAR}` interpolation, ephemeral env/OIDC secrets, zero disk secret caches).
- **Universal `fsspec` JSONL Storage**: Core writes append-only `.jsonl` / `.jsonl.gz` observation envelopes and immutable `RunManifest` artifacts via `fsspec` (`file://`, `s3://` + `endpoint_url` for AWS S3/Cloudflare R2/B2/MinIO via `[s3]`, `gs://` via `[gcs]`, `az://`, `hf://`).
- **Vendor-Neutral Observability**: Core depends only on `opentelemetry-api` + `structlog` JSON logging (`run_id`, `endpoint`, `record_id`, `record_hashes`), exporting standard OTLP spans to any collector via optional `[otel]` and `OTEL_EXPORTER_OTLP_ENDPOINT`.

### Out of Scope (Zero-Compatibility Cuts and Deferrals)

- `pydantic-ai-slim` (`TestModel`/`FunctionModel`, `Agent.instrument_all()`, `InstrumentationSettings`), `litellm`, `models-dev`, vendor SDK matrices (`google-genai`, `openai.AzureOpenAI`), and `ClientType` routing.
- All Batch APIs (`BatchProducer`, `batch_index`, `custom_id` batch bijection) -- deferred out of v2.0.
- Separate `llm`/`cots`/`embedding`/`batch` producer hierarchies, `toxicity/` classifier suite, and `imagegen`.
- Core `duckdb`, `polars`, `pyarrow`, `DVC`, hardcoded Parquet, and heavy extras (`[ml-heavy]`, `[evals]`, `[vertex]`, `[azure]`, `[duckdb]`, `[polars]`).
- Hydra/OmegaConf (`_target_`), multi-file `study.yaml` + `models.yaml`, disk-cached `models.json`, hardcoded cloud defaults, and cross-repo Copier fragments.
- Continuous daemons (`Consumer`, `SessionManager`, `slackbot`, `recoveryrunner`), A2A pub/sub orchestration (`Orchestrator`, `HostAgent`, `GroupchatProcessor`), `frontend/chat` (`automod`), built-in `pyzotero`/`selenium`/`gspread`/`themoviedb`, `QualScore`/`LLMScorer`, `traceloop-sdk`, and `weave` stubs.

## Zero-Compat v2 Core Interfaces

Interfaces below are declarative v2.0 contracts. Implementation replaces 0.x modules cleanly without compatibility wrappers for legacy `Agent`/`Orchestrator`/`LiteLLMWrapper` classes. Full `CollectConfig` model schemas and `collect(...)` / `http_endpoint(...)` / `load_records(...)` signatures live in [`connectors-and-configuration.md`](connectors-and-configuration.md).

```python
class ObservableWrapper(Protocol):
    """Generic httpx observable API wrapper constructing Observation once (including HTTPStatusError raw_response capture)."""

    async def call(self, record: Record, manifest: RunManifest) -> Observation: ...


class OpenAIAdapter(Protocol):
    """Thin OpenAI-compatible httpx adapter defaulting base_url to OpenRouter."""

    base_url: str  # Default: "https://openrouter.ai/api/v1"

    def build_payload(self, record: Record, manifest: RunManifest) -> dict[str, Any]: ...
    def parse_response(self, raw_response: dict[str, Any]) -> ParsedResponse: ...


class ObservationSink(Protocol):
    """Append-only fsspec JSONL sink validating schema_version before atomic write."""

    async def write_manifest(self, manifest: RunManifest) -> str: ...
    async def write_observations(self, observations: Sequence[Observation]) -> str: ...
    async def existing_keys(self, query: BackfillKeyFilter) -> set[ObservationKey]: ...
```

### Parameter, Prefix-Caching, and Concurrency Contracts

- **Researcher-Explicit Generation Parameters**: Methodology parameters (`temperature`, `max_tokens`, `top_p`, `seed`, prompt template, output schema) MUST be declared explicitly in `buttermilk.collect(...)` or `buttermilk.yaml` before run start and recorded in `RunManifest`. Buttermilk MUST NOT invent hidden generation defaults.
- **Prompt-Caching Static Prefix Ordering & Wire Gating**: Prompt assembly MUST emit a single leading system block (`[system_prompt, active_criterion_rubric, output_schema]`, placing any shared multi-criterion codebook explicitly in `system_prompt`), pass the criterion label/identifier (never raw file text) to `Observation.criterion`, `RunManifest.request_provenance[*].criterion`, and Jinja2 `{{ criterion }}`, and execute sweeps in **prefix-major scheduler order (`endpoint -> criterion -> prompt -> record -> repeat`)**. Top-level `CollectConfig.provider` defaults are gated off on non-OpenRouter endpoints (`openrouter_provider = None` in `RunManifest`), whereas setting explicit `LLMEndpoint.provider` on a non-OpenRouter `base_url` MUST fail config validation loudly; `OpenAIAdapter` gates Anthropic `cache_control` breakpoints by model/route capability plus token floor so direct OpenAI-compatible or local `vLLM`/`Ollama` servers never reject unknown wire fields. Provider minimum prefix floors vary by family:

  | Provider / Family                                      | Caching Mechanism                                                | Minimum Prefix Floor (Tokens)                                       |
  | ------------------------------------------------------ | ---------------------------------------------------------------- | ------------------------------------------------------------------- |
  | Gemini & Vertex AI                                     | Implicit on leading `systemInstruction`; ignores `cache_control` | 2,048 (4,096 on 3.x)                                                |
  | Anthropic (direct & Vertex)                            | Explicit `cache_control: {"type": "ephemeral"}` breakpoint       | Opus 4.x / Haiku 4.5: 4,096; Sonnet 4.6: 2,048; older Sonnet: 1,024 |
  | OpenAI                                                 | Implicit common leading prefix; optional `prompt_cache_key`      | 1,024                                                               |
  | Open-weights MaaS (Llama, DeepSeek, Mistral on Vertex) | None                                                             | N/A (exclude from cache assertions)                                 |
- **Operational Concurrency and Backoff Profiles**: Rate-limit `concurrency` (`max_in_flight`) and retry `backoff` (`initial_delay_s`, `max_delay_s`, `max_attempts`, `max_wait_s`, `connect_timeout_s`, `read_timeout_s`, applied by `httpx-retries`) remain configurable operational policy recorded in `RunManifest`.

## Failure-Prevention Invariants

- **Verbatim `raw_response` and Non-Mutating Validation**: Every `Observation` envelope persists the untouched wire JSON (`raw_response`). Optional structured JSON-schema validation and LLM usage/cost surfacing NEVER strip or mutate `raw_response`.
- **Blind Reference Isolation**: Input preparation MUST strip configured `reference_fields` prior to call execution and record `record_hashes[]` (SHA-256 of stripped stimulus inputs). Outbound payload assembly MUST fail loudly if any forbidden reference key leaks.
- **Fail-Loud Errors**: Invalid config (`extra="forbid"`), unresolved `${ENV_VAR}` placeholders, missing secrets, schema mismatches, or sink write failures MUST raise immediately. Per-item API/inference errors MUST be recorded explicitly as `status="error"` observations with diagnostic `error_type` and `error_message` (never coerced to null outputs).
- **Targeted Backfills Without Cartesian Multiplication**: Re-run planning computes a NULL-safe anti-join over `(record_id, record_hash, endpoint_id, COALESCE(request_hash, ''), model_alias, repeat_idx)` against existing done observations (`status="ok"`, a refusal, or unusable output) in the target `.jsonl` / `.jsonl.gz` store. Only missing or failed cells execute.
- **Dry-Run and Smoke Gates**: Every sweep entrypoint exposes `--dry-run` (validates `buttermilk.yaml`, `${ENV_VAR}` resolution, `reference_fields` stripping, prefix ordering, and backfill count with zero network calls) and `--smoke N` (executes `N` records end-to-end and verifies `Observation` + `RunManifest` persistence before full submission).
- **Versioned Observation Envelopes**: Every `Observation` and `RunManifest` carries explicit SemVer `schema_version`. Sinks validate schema conformance before writing and refuse unversioned payloads or incompatible major versions.

## Observability vs. Research Data Boundary

- **Research Store (Append-Only)**: `.jsonl` / `.jsonl.gz` `Observation` envelopes + immutable `RunManifest` JSON artifacts written via `fsspec` are primary scholarly evidence. Write failures abort the run.
- **Operational Telemetry (Vendor-Neutral)**: `structlog` JSON logs (`run_id`, `endpoint`, `record_id`, `record_hashes`) and `opentelemetry-api` spans (exported over OTLP when optional `[otel]` and `OTEL_EXPORTER_OTLP_ENDPOINT` are configured) capture operational diagnostics. Disabling telemetry MUST NOT alter `Observation` content, and trace spans MUST NOT serve as the dataset of record.

## Verifiable Acceptance Criteria

- **Lean Core Dependency Isolation**: Core v2 `pyproject.toml` excludes `pydantic-ai-slim`, `litellm`, `models-dev`, `duckdb`, `polars`, `pyarrow`, `hydra-core`, `omegaconf`, `pyzotero`, `fastapi`, `slack-bolt`, `torch`, `transformers`, and `traceloop-sdk`.
- **Dry-Run Pre-Flight**: Running `--dry-run` validates `buttermilk.yaml` (`extra="forbid"`), resolves `${ENV_VAR}` placeholders, strips `reference_fields`, verifies prefix ordering, and exits `0` with zero outbound network calls.
- **Verbatim `raw_response` Persistence**: Append-only `.jsonl` / `.jsonl.gz` envelopes persist untouched wire JSON `raw_response` (unmodified by optional schema validation or usage/cost surfacing) alongside an immutable `RunManifest` containing zero secret material.
- **Backfill Idempotency**: Re-running an already-completed sweep executes zero API calls; removing 2 observations or switching 1 to `status="error"` executes only those cells on backfill without mutating existing `.jsonl` / `.jsonl.gz` files.
- **Blind Reference Isolation & Prefix Stability**: Input preparation strips configured `reference_fields` before call execution, failing loudly if forbidden keys leak; prompt serialization places the single leading system block (`cache_control`) strictly before per-record variable turns.
