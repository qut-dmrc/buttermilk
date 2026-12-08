# Connectors, Configuration, and Study Starter Specification

- **Status**: Target Specification (v2.0)

## Configuration, Secrets, and Entrypoint

Buttermilk v2.0 replaces multi-file Hydra/OmegaConf composition and disk-cached `models.json` registries with a Python-first entrypoint (`buttermilk.collect(...)`) paired with **one flat Pydantic-validated YAML file (`buttermilk.yaml`, `extra="forbid"`)**. Core configuration contains zero project-specific cloud project IDs, bucket names, dataset IDs, or secret names. API keys and service tokens enter strictly in memory via `${ENV_VAR}` (`os.environ`) or OIDC ephemeral credentials and never touch `~/.cache/buttermilk/models/` or `RunManifest`/`Observation` outputs.

### Conventions Comparison (Matrix, Promptfoo, dlt rest_api)

We surveyed three established YAML/declarative conventions before locking `buttermilk.yaml`:

| Convention                                                                                                                                                | Readability & Structure                                                                                          | Interpolation & Expressions                                                                                   | Custom DSL Magic & Buttermilk Decision                                                                                                                                                                                                                                                                                                                                                                     |
| --------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [GitHub Actions `strategy.matrix`](https://docs.github.com/actions/writing-workflows/choosing-what-your-workflow-does/workflow-syntax-for-github-actions) | Flat list axes defining a clean Cartesian sweep across independent dimensions; trivial to scan and diff.         | Uses `${{ matrix.* }}` and `${{ secrets.* }}` evaluator syntax with inline expression functions.              | **Adopt** flat YAML list axes (`endpoints`, `prompts`, `criteria`) for homogeneous sweeps. **Reject** `${{ ... }}` expressions and `include`/`exclude` patching rules; conditional or chained passes stay in Python.                                                                                                                                                                                       |
| [Promptfoo `promptfooconfig.yaml`](https://www.promptfoo.dev/docs/configuration/reference/)                                                               | Line-1 `# yaml-language-server: $schema=...` modeline paired with top-level `prompts` x `providers` sweep lists. | Nunjucks `{{var}}` inside prompts/tests plus `{{env.VAR}}` and inline JS/Python assertion hooks.              | **Adopt** line-1 [`yaml-language-server` `$schema`](https://github.com/redhat-developer/yaml-language-server/blob/main/README.md) modeline, strict Pydantic v2 `ConfigDict(extra="forbid")` JSON Schema, and `prompts` x `endpoints` LLM lists. **Reject** YAML-embedded eval assertions and script hooks; Jinja2 `{{ var }}` lives strictly in external `prompts/` files rendered with `StrictUndefined`. |
| [`dlt` Declarative `rest_api`](https://dlthub.com/docs/dlt-ecosystem/verified-sources/rest_api)                                                           | Separates client defaults from endpoint HTTP fields (`base_url`, `path`, `method`, `headers`, `params`).         | Supports `{resources.<parent>.<field>}` and `{incremental.last_value}` path interpolation plus `dlt.secrets`. | **Adopt** declarative HTTP fields (`base_url`, `path`, `method`, `headers`, `query_params`, `body`) on static `cots` and `rest` endpoints. **Reject** `{...}` path-interpolation DSLs in YAML; dynamic per-record URLs and pagination stay in Python (`buttermilk.http_endpoint(...)` or upstream `[dlt]`).                                                                                                |

Across all configuration fields, `${ENV_VAR}` interpolation is **strictly single-purpose**: it substitutes a required environment variable matching `^[A-Z_][A-Z0-9_]*$` and fails loudly when unset or empty. Default-value syntax (`${VAR:-default}`), YAML expression evaluators (`${{ ... }}`), and template rendering inside YAML keys are forbidden.

### Python-First Entrypoint (`buttermilk.collect`)

When a study outgrows a homogeneous matrix sweep (multi-step critique/reconcile passes, conditional synthesis on divergent items, targeted non-Cartesian backfills, or per-record REST/GraphQL URL construction), the researcher calls `buttermilk.collect(...)` directly in Python:

```python
async def collect(
    config: str | Path | CollectConfig | None = None,
    *,
    records: Iterable[Record] | None = None,
    corpus: str | Path | None = None,
    endpoints: Sequence[EndpointConfig | ObservableWrapper] | None = None,
    prompts: Sequence[str | Path] | None = None,
    system_prompt: str | Path | None = None,
    output_schema: str | Path | dict[str, Any] | None = None,
    params: GenerationParams | None = None,
    sink: str | Path | SinkConfig | None = None,
    reference_fields: Sequence[str] | None = None,
    criteria: Sequence[str] | None = None,
    repeats: int | None = None,
    concurrency: int | None = None,
    backoff: BackoffConfig | None = None,
    backfill: bool = True,
    dry_run: bool = False,
    smoke: int | None = None,
    limit: int | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
) -> CollectResult: ...


def http_endpoint(
    fn: Callable[[Record, httpx.AsyncClient], Awaitable[dict[str, Any]]],
    *,
    endpoint_id: str | None = None,
    model_alias: str | None = None,
    headers: dict[str, str] | None = None,
    reference_fields: Sequence[str] = (),
    concurrency: int | None = None,
    backoff: BackoffConfig | None = None,
) -> ObservableWrapper: ...


def load_records(
    source: str | Path,
    *,
    id_field: str = "record_id",
    content_field: str = "content",
    reference_fields: Sequence[str] = (),
    metadata_fields: Sequence[str] | None = None,
    limit: int | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
) -> list[Record]: ...


def load_config(path: str | Path) -> CollectConfig: ...
```

- **`http_endpoint(fn)` wrapper**: Wraps an `async def(Record, httpx.AsyncClient) -> dict` handler into an `ObservableWrapper` preserving untouched wire `raw_response`, pre-call `reference_fields` stripping, `record_hashes[]`, `${ENV_VAR}` header resolution without secret leakage, and explicit `status="error"` recording on HTTP/client exceptions.
- **`CollectResult`**: Immutable Pydantic result carrying `manifest: RunManifest`, `sink_uri: str`, `observation_uris: list[str]`, `observations_written: int`, `skipped_backfill: int`, `ok_count: int`, `error_count: int`, `dry_run: bool`, and `read_observations() -> list[Observation]` for streaming downstream inspection via `fsspec` in multi-step Python pipelines.
- **`backfill=True` default**: Both `buttermilk.collect(...)` and `buttermilk collect` default to `backfill=True`, computing the NULL-safe anti-join over `(record_id, record_hash, endpoint_id, COALESCE(request_hash, ''), model_alias, repeat_idx)` against existing `status="ok"` rows in the target sink without overwriting or mutating prior `.jsonl` / `.jsonl.gz` files.
- **`--dry-run` / `--smoke N` parity**: Setting `dry_run=True` (`--dry-run`) validates `CollectConfig`, resolves `${ENV_VAR}` placeholders, loads records and checks `reference_fields` stripping, verifies static leading system-block prompt ordering, and reports pending backfill cells with zero outbound network calls and zero writes. Setting `smoke=N` (`--smoke N`) slices corpus input to the first `N` records after stripping and executes the full pipeline end to end.

### Flat `CollectConfig` Model and Published JSON Schema

Every configuration model uses `ConfigDict(extra="forbid")` so unknown keys fail immediately in both Python and YAML validation:

```python
class GenerationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(ge=0.0, le=2.0)  # Required
    max_tokens: int = Field(ge=1)               # Required
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)  # Transmitted only when declared
    seed: int | None = None                                    # Transmitted only when declared


class BackoffConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    initial_delay_s: float = Field(default=1.0, gt=0.0)
    max_delay_s: float = Field(default=60.0, gt=0.0)
    max_attempts: int = Field(default=5, ge=1)


class OpenRouterProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order: list[str] | None = None
    only: list[str] | None = None
    ignore: list[str] | None = None
    allow_fallbacks: bool | None = None
    require_parameters: bool | None = None
    data_collection: Literal["allow", "deny"] | None = None
    zdr: bool | None = None
    sort: Literal["price", "throughput", "latency"] | None = None


class SinkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uri: str = Field(min_length=1)
    endpoint_url: str | None = None
    storage_options: dict[str, str] = Field(default_factory=dict)


class LLMEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    kind: Literal["llm"] = "llm"
    model: str = Field(min_length=1)
    base_url: str = "https://openrouter.ai/api/v1"
    api_key: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    params: GenerationParams | None = None
    provider: OpenRouterProviderConfig | None = None
    prompts: list[str] | None = None
    criteria: list[str] | None = None
    system_prompt: str | None = None
    output_schema: str | dict[str, Any] | None = None
    repeats: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1)
    backoff: BackoffConfig | None = None


class COTSEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    kind: Literal["cots"] = "cots"
    base_url: str = Field(min_length=1)
    path: str = ""
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    query_params: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    criteria: list[str] | None = None
    repeats: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1)
    backoff: BackoffConfig | None = None


class RESTEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    kind: Literal["rest"] = "rest"
    base_url: str = Field(min_length=1)
    path: str = ""
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET"
    headers: dict[str, str] = Field(default_factory=dict)
    query_params: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    criteria: list[str] | None = None
    repeats: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1)
    backoff: BackoffConfig | None = None


class MCPServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transport: Literal["stdio", "streamable_http"]
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)


EndpointConfig = Annotated[LLMEndpoint | COTSEndpoint | RESTEndpoint, Field(discriminator="kind")]


class CollectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["2.0.0"] = "2.0.0"
    corpus: str = Field(min_length=1)
    sink: str | SinkConfig
    reference_fields: list[str] = Field(default_factory=list)
    system_prompt: str | None = None
    prompts: list[str] = Field(default_factory=list)
    criteria: list[str] = Field(default_factory=list)
    output_schema: str | dict[str, Any] | None = None
    params: GenerationParams | None = None
    provider: OpenRouterProviderConfig | None = None
    repeats: int = Field(default=1, ge=1)
    concurrency: int = Field(default=10, ge=1)
    backoff: BackoffConfig = Field(default_factory=BackoffConfig)
    endpoints: list[EndpointConfig] = Field(min_length=1)
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)
```

Cross-field validators and sweep scoping invariants:

- **Explicit LLM generation parameters**: Every `LLMEndpoint` (`kind="llm"`) MUST have `GenerationParams` (`temperature` and `max_tokens` required; `top_p` and `seed` optional and omitted from outbound payloads unless declared) either on the endpoint or at top-level `CollectConfig.params`. Missing `params` raises a validation error immediately.
- **Unique endpoint IDs & `RunManifest` mapping**: `endpoints[*].id` must be unique; each entry maps to `model_alias` and `RunManifest.endpoints[ep.id]` (`endpoint_kind` records `"llm"`, `"cots"`, or `"rest"`).
- **Strict `${ENV_VAR}` failure**: Any `${...}` placeholder across `corpus`, `sink`, `endpoints`, or `mcp_servers` that fails `^[A-Z_][A-Z0-9_]*$` or resolves to an unset/empty environment variable fails loudly during config validation. Always quote `"${ENV_VAR}"` inside YAML flow mappings (`{ key: "${ENV_VAR}" }`) for valid YAML parsing. Secrets stay strictly in memory and never serialize to `RunManifest` or `Observation`.
- **Mixed COTS/REST and LLM axis isolation**: Top-level `prompts` and `params` apply exclusively to `kind="llm"`. `COTSEndpoint` and `RESTEndpoint` never multiply over LLM `prompts` (or top-level `criteria`) unless explicit `endpoint.criteria` are declared on that endpoint (preserving `Observation.request_hash = None` for fixed COTS/REST calls), and each endpoint supports per-endpoint `repeats`, `concurrency`, and `backoff` overrides.
- **MCP transport mutual exclusion**: `MCPServerConfig` requires `command` (and forbids `url`) for `transport="stdio"`, and requires `url` (and forbids `command`) for `transport="streamable_http"`.
- **Static leading prefix caching**: `system_prompt`, `criteria`, and `output_schema` serialize deterministically into a single leading system block (with Anthropic `cache_control` breakpoints) ahead of per-record user turns.
- **Published Draft 2020-12 JSON Schema**: `CollectConfig.model_json_schema()` exports a Draft 2020-12 JSON Schema (`"$schema": "https://json-schema.org/draft/2020-12/schema"`, `"additionalProperties": false` on root and every object `$defs` entry) to planned `schemas/buttermilk.schema.json` on `dev`. Study `buttermilk.yaml` files declare `# yaml-language-server: $schema=https://raw.githubusercontent.com/qut-dmrc/buttermilk/dev/schemas/buttermilk.schema.json` on line 1 (or `# yaml-language-server: $schema=./schemas/buttermilk.schema.json` locally before Phase 1 publishes on `dev`).

### Validated Multi-Study Archetype Examples

All YAML examples below validate cleanly against both `CollectConfig` and the exported Draft 2020-12 JSON Schema; all Python examples pass `ast.parse` and keep complex orchestration outside YAML.

#### Archetype: Multi-Criteria Blind Judging

Evaluates 4 criteria x 3 OpenRouter models x 5 repeats with `reference_fields: [ground_truth]` stripped pre-call, ZDR routing, structured `output_schema`, and rate-limit policy in 17 lines of YAML:

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/qut-dmrc/buttermilk/dev/schemas/buttermilk.schema.json
corpus: corpora/items.jsonl
sink: observations/blind_judging.jsonl.gz
reference_fields: [ground_truth]
system_prompt: prompts/judge_system.md
prompts: [prompts/judge_turn.j2]
output_schema: prompts/judgment.schema.json
criteria: [clarity, accuracy, fairness, harm]
repeats: 5
concurrency: 12
backoff: { initial_delay_s: 1.0, max_delay_s: 30.0, max_attempts: 4 }
params: { temperature: 0.2, max_tokens: 1024 }
provider: { zdr: true, data_collection: deny }
endpoints:
  - { id: flagship, kind: llm, model: anthropic/claude-sonnet-4 }
  - { id: mid-tier, kind: llm, model: openai/gpt-4o }
  - { id: fast, kind: llm, model: google/gemini-2.5-flash }
```

Multi-step critique or reconciliation passes chain in Python by calling `await buttermilk.collect(...)` once for initial judging, reading `res.read_observations()` to build stripped follow-up `Record` inputs (never re-attaching `ground_truth`), and calling `await buttermilk.collect(...)` a second time with a critique/reconcile template and `repeats=1`.

#### Archetype: Dual-Path Content Moderation & Divergence Ensemble

Pairs deterministic COTS endpoints (`repeats: 1`, ignoring `prompts`) with a 3-judge LLM ensemble (`repeats: 10`, `temperature: 0.7`, stripping `[label, profile_bio, author_history]`) in 20 lines of YAML:

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/qut-dmrc/buttermilk/dev/schemas/buttermilk.schema.json
corpus: corpora/posts.jsonl
sink: observations/moderation.jsonl.gz
reference_fields: [label, profile_bio, author_history]
prompts: [prompts/mod_judge.j2]
params: { temperature: 0.7, max_tokens: 512 }
endpoints:
  - id: perspective
    kind: cots
    base_url: https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze
    query_params: { key: "${PERSPECTIVE_API_KEY}" }
    repeats: 1
  - id: openai_mod
    kind: cots
    base_url: https://api.openai.com/v1/moderations
    headers: { Authorization: "Bearer ${OPENAI_API_KEY}" }
    repeats: 1
  - { id: judge_a, kind: llm, model: anthropic/claude-sonnet-4, repeats: 10 }
  - { id: judge_b, kind: llm, model: openai/gpt-4o, repeats: 10 }
  - { id: judge_c, kind: llm, model: google/gemini-2.5-pro, repeats: 10 }
```

Conditional `SYNTH` meta-synthesis runs only on divergent items in 15 lines of Python:

```python
from collections import defaultdict
import buttermilk
from buttermilk import GenerationParams, LLMEndpoint, Record

async def run_moderation() -> None:
    res = await buttermilk.collect("buttermilk.yaml")
    by_id = defaultdict(list)
    for obs in res.read_observations():
        by_id[obs.record_id].append(obs)
    div = [Record(record_id=k, content="\n".join(str(o.parsed_output or o.raw_response) for o in g))
           for k, g in by_id.items() if len({str(o.parsed_output or o.raw_response) for o in g if o.status == "ok"}) > 1]
    if div:
        synth = LLMEndpoint(id="synth", model="anthropic/claude-sonnet-4")
        await buttermilk.collect("buttermilk.yaml", records=div, prompts=["prompts/synth.j2"],
            endpoints=[synth], params=GenerationParams(temperature=0.2, max_tokens=1024), repeats=1)
```

#### Archetype: Political-Speech Multi-Template Sweep & Targeted Backfill

Sweeps a CSV speech corpus across 7 `.j2` templates x 10 models x 5 repeats with shared prefix-cached `system_prompt`, explicit ZDR routing, and `reference_fields: [has_restrictive_law]` in 20 lines of YAML:

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/qut-dmrc/buttermilk/dev/schemas/buttermilk.schema.json
corpus: corpora/speeches.csv
sink: observations/speech_sweep.jsonl.gz
reference_fields: [has_restrictive_law]
system_prompt: prompts/speech_system.md
prompts: [p/1.j2, p/2.j2, p/3.j2, p/4.j2, p/5.j2, p/6.j2, p/7.j2]
repeats: 5
params: { temperature: 0.3, max_tokens: 1024 }
provider: { zdr: true, data_collection: deny }
endpoints:
  - { id: m1, kind: llm, model: anthropic/claude-sonnet-4 }
  - { id: m2, kind: llm, model: anthropic/claude-3.5-haiku }
  - { id: m3, kind: llm, model: openai/gpt-4o }
  - { id: m4, kind: llm, model: openai/gpt-4o-mini }
  - { id: m5, kind: llm, model: google/gemini-2.5-pro }
  - { id: m6, kind: llm, model: google/gemini-2.5-flash }
  - { id: m7, kind: llm, model: meta-llama/llama-3.3-70b-instruct }
  - { id: m8, kind: llm, model: qwen/qwen-2.5-72b-instruct }
  - { id: m9, kind: llm, model: mistralai/mistral-large-2411 }
  - { id: m10, kind: llm, model: deepseek/deepseek-chat }
```

Targeted `repeats=1` backfill on pre-resolved records runs strictly on the selected `(records, prompt, endpoint)` slice without multiplying across all 7 templates x 10 models (15 lines of Python):

```python
import buttermilk

async def backfill_targets() -> None:
    cfg = buttermilk.load_config("buttermilk.yaml")
    records = buttermilk.load_records(cfg.corpus, reference_fields=cfg.reference_fields)
    targets = [r for r in records if r.record_id in {"sp_0042", "sp_0198"}]
    m7 = [ep for ep in cfg.endpoints if ep.id == "m7"]
    await buttermilk.collect(
        cfg,
        records=targets,
        prompts=["p/3.j2"],
        endpoints=m7,
        repeats=1,
        backfill=True,
    )
```

#### Archetype: Seed-Matched REST & GraphQL Availability Collection

Dynamic per-record URL paths and GraphQL query payloads belong in Python rather than a YAML path-interpolation DSL. Using `buttermilk.http_endpoint(...)` + `buttermilk.collect(...)` over title seeds queries both TMDB-style REST and GraphQL availability endpoints with `${ENV_VAR}` auth, `concurrency=8`, an S3/R2 sink, and lossless `raw_response` JSONL persistence in 15 lines of Python:

```python
import asyncio, httpx, buttermilk
from buttermilk import Record, SinkConfig
async def fetch_tmdb(rec: Record, http: httpx.AsyncClient) -> dict:
    url = f"https://api.themoviedb.org/3/movie/{rec.metadata['tmdb_id']}/watch/providers"
    return (await http.get(url)).raise_for_status().json()
async def fetch_gql(rec: Record, http: httpx.AsyncClient) -> dict:
    body = {"query": "query($id:ID!){title(id:$id){offers{provider}}}", "variables": {"id": rec.record_id}}
    return (await http.post("https://api.example.invalid/graphql", json=body)).raise_for_status().json()

async def collect_availability() -> None:
    tmdb = buttermilk.http_endpoint(fetch_tmdb, headers={"Authorization": "Bearer ${TMDB_TOKEN}"})
    gql = buttermilk.http_endpoint(fetch_gql, headers={"Authorization": "Bearer ${AVAIL_TOKEN}"})
    sink = SinkConfig(uri="s3://study-bucket/availability/", endpoint_url="${R2_ENDPOINT_URL}")
    await buttermilk.collect(corpus="corpora/title_seeds.jsonl", endpoints=[tmdb, gql], sink=sink, concurrency=8)
asyncio.run(collect_availability())
```

Teams needing paginated API ingestion upstream of `title_seeds.jsonl` or SQL warehouse loading downstream of `observations/` can attach the optional `[dlt]` extra (`dlt.sources.rest_api` upstream; `raw_response` typed as `data_type="json"` downstream) without adding a path-template DSL to `buttermilk.yaml`.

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

- **Draft 2020-12 JSON Schema & Strict Keys**: `CollectConfig.model_json_schema()` exports a valid Draft 2020-12 schema with `"additionalProperties": false` on root and all object definitions; unknown keys fail both JSON Schema validation and `CollectConfig` (`extra="forbid"`).
- **Strict `${ENV_VAR}` & LLM Parameter Enforcement**: Unresolved `${ENV_VAR}` placeholders, default/expression syntax (`${VAR:-default}`, `${{ ... }}`), and `kind="llm"` endpoints lacking top-level or endpoint-level `GenerationParams` (`temperature`, `max_tokens`) fail loudly before any API call.
- **Mixed COTS/LLM Axis Isolation**: Sweeps combining `cots`/`rest` and `llm` endpoints execute `cots`/`rest` endpoints strictly per `(record, repeat)` with per-endpoint `repeats`/`concurrency` overrides without multiplying over LLM `prompts` unless explicit `endpoint.criteria` are declared on that endpoint.
- **Zero Secret Persistence**: Running sweeps with env or OIDC credentials creates zero files under `~/.cache/buttermilk/models/` and writes zero secret values into `RunManifest` or `Observation` outputs.
- **Storage Parity**: Running the same study starter against `file://`, `[s3]` (`s3://` + `endpoint_url`), and `[gcs]` (`gs://`) produces identical `Observation` JSONL envelopes and `RunManifest` records differing only in storage URIs.
- **MCP Isolation**: Removing Zotero credentials or `[mcp]` does not prevent `buttermilk` installation or core unit tests from passing (`ZOTERO_LIBRARY_ID="0"` CI workarounds eliminated); Zotero access activates only when `[mcp]` and an external `zotero-mcp` server are configured.
- **Starter Readiness**: Copying `examples/study-starter/` runs `--dry-run` and `--smoke 2` cleanly via `uv run` with zero hardcoded cloud defaults.
