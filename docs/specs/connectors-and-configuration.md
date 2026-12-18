# Connectors and Configuration Specification

- **Status**: Target Specification (v2.0)

## Configuration, Secrets, and Entrypoint

Buttermilk v2.0 replaces multi-file Hydra/OmegaConf composition and disk-cached `models.json` registries with a Python-first entrypoint (`buttermilk.collect(...)`) paired with **one flat Pydantic-validated YAML file (`buttermilk.yaml`, `extra="forbid"`)**. Core configuration contains zero project-specific cloud project IDs, bucket names, dataset IDs, or secret names. API keys and service tokens enter strictly in memory via `${ENV_VAR}` (`os.environ`) or OIDC ephemeral credentials and never touch `~/.cache/buttermilk/models/` or `RunManifest`/`Observation` outputs.

Across all configuration fields, `${ENV_VAR}` interpolation is **strictly single-purpose**: it substitutes a required environment variable matching `^[A-Z_][A-Z0-9_]*$` and fails loudly when unset or empty. Default-value syntax (`${VAR:-default}`), YAML expression evaluators (`${{ ... }}`), and template rendering inside YAML keys are forbidden.

### Python-First Entrypoint (`buttermilk.collect`)

When a study outgrows a homogeneous LLM matrix sweep (non-OpenAI-compatible COTS classifiers, custom REST/GraphQL endpoints, sequential chained passes, or targeted non-Cartesian backfills), the researcher calls `buttermilk.collect(...)` and `buttermilk.http_endpoint(...)` directly in Python:

```python
async def collect(
    config: str | Path | CollectConfig | None = None,
    *,
    records: Iterable[Record] | None = None,
    corpus: str | Path | CorpusConfig | None = None,
    endpoints: Sequence[LLMEndpoint | ObservableWrapper] | None = None,
    prompts: Sequence[str | Path] | None = None,
    system_prompt: str | Path | None = None,
    output_schema: str | Path | dict[str, Any] | None = None,
    params: GenerationParams | None = None,
    provider: OpenRouterProviderConfig | None = None,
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
    fn: Callable[[Record, httpx.AsyncClient], Awaitable[dict[str, Any] | list[Any] | str]],
    *,
    endpoint_id: str | None = None,
    endpoint_kind: Literal["cots", "rest"] = "rest",
    model_alias: str | None = None,
    base_url: str | None = None,
    provider_model_id: str | None = None,
    headers: dict[str, str] | None = None,
    reference_fields: Sequence[str] = (),
    repeats: int | None = None,
    concurrency: int | None = None,
    backoff: BackoffConfig | None = None,
) -> ObservableWrapper: ...


def load_records(
    source: str | Path | CorpusConfig,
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

- **`http_endpoint(fn, ...)` wrapper**: Routes all non-OpenAI-compatible COTS classifiers (such as Perspective or OpenAI Moderations) and custom REST/GraphQL endpoints cleanly in Python. Defaults `endpoint_id = fn.__name__`, `model_alias = endpoint_id`, and `provider_model_id = endpoint_id` when omitted, accepts optional `base_url: str | None = None` (`RunManifest.endpoints[*].base_url` is nullable for dynamic-URL callables), and exposes `endpoint_id`, `endpoint_kind`, `model_alias`, `base_url`, `provider_model_id`, `headers`, `reference_fields`, `repeats`, `concurrency`, and `backoff` metadata directly on the returned `ObservableWrapper` for `RunManifest` and backfill key planning. `ObservableWrapper` preserves untouched wire `raw_response`, strips `reference_fields` pre-call (`part_hashes[]` / `Observation.record_hashes[]`), and resolves `${ENV_VAR}` headers without secret leakage. Retries happen inside the `httpx.AsyncClient` through `httpx-retries` (`RetryTransport`), so LLM calls and `http_endpoint` callables share them: `408`/`429`/`500`/`502`/`503`/`504`/`529` responses and connect/read timeouts and network errors raised before the response headers arrive are retried (POST included), as described under "Waiting and retrying" below. When retries run out the wrapper catches `httpx.HTTPStatusError` (from `.raise_for_status()` or adapter calls) and persists `exc.response.json()` (or `exc.response.text` fallback) into `Observation.raw_response` on terminal `status="error"`; other failures (including a timeout while reading the body, which is not retried) are recorded as `status="error"` with the original exception type, and a re-run with backfill retries them.
- **Waiting and retrying**: A server's `Retry-After` is obeyed in full, however long, even above `max_delay_s`. Without one, the base wait starts at `initial_delay_s` and doubles with each wait (counted per call, not taken from elapsed time) but never exceeds `max_delay_s` (default 60 s, since most LLM quotas reset per minute): about 5, 10, 20, 40, 60, 60 s. Each wait is jittered down by up to half, so parallel workers do not retry in step and the cap is never exceeded. `max_wait_s` is a limit on one call's total waiting, one hour by default (`null` means no limit): when the next wait would take it past that, the last response or error is saved at once, never sent before the server allowed. A `429` is limited only by `max_wait_s`; `408`, `500`, `502`, `503`, `504`, `529` ("overloaded"), timeouts and network errors are retried too and are also limited by `max_attempts` (counting the first try), because a retried timeout may be billed again. A `429` that outlasts `max_wait_s` (an exhausted daily quota, say) is saved as `status="error"` with `error_class="http"` and `error_type="429"`, and the next run with backfill asks again. If you hit limits often, lower `concurrency`. Each worker waits on its own; there is no shared pause. httpx-retries does the retrying; buttermilk changes only what it does differently (Retry-After uncapped, 429s outside `max_attempts`, a capped per-wait doubling, no shortened last wait). The resolved `backoff` settings, `max_delay_s` included, are recorded in `RunManifest`.
- **Every try is on record**: Each observation keeps the exact body of every request sent (`requests`; no headers, URL without its query string) and every try that failed (`failed_attempts`: start time, status, response headers, body, or the exception's name and text, and the wait that followed), for LLM endpoints and `http_endpoint` callables alike. Each failed try is also logged as one `attempt_failed` line: before its wait, with the platform's message, the wait (`wait_s`) and the call's total waited so far (`waited_s`), so a long wait is visible and explained; a try no wait followed is logged when the call ends. Giving up early is logged as `retry_stopped`, with the same redaction as other fields.
- **Logins that expire**: An endpoint with `auth: google` (or `http_endpoint(fn, auth="google")`) sends the machine's Google application-default login (`gcloud auth application-default login`) as a bearer token. google-auth renews it whenever it has expired or is about to, so a run can last a week. Nothing is guessed from the URL: without `auth`, no login is sent. It needs the `[google]` extra (`google-auth` with `requests`, which renewal uses). From Python, `auth` also takes any `httpx.Auth` object. `auth` cannot be combined with `api_key` or an `Authorization` header. The token is added under the retry layer, so every try carries a token that is valid when it is sent, including a retry after a long `Retry-After`. All calls to one endpoint share one login, so concurrent calls share one renewal. The first token is fetched at setup, and in `--dry-run`, so a missing package or a bad login fails before any cell runs. A `401` triggers one renewal and one resend. If renewal is refused (the login was revoked or has expired), or a `401` persists after a renewal, the run stops: finished observations are saved, the error says to run `gcloud auth application-default login`, and running the same command again resumes. A token server that cannot be reached is retried like any network error and recorded in `failed_attempts` (it is not counted in `attempt`, since nothing was sent). Tokens are never saved or logged, and a token a platform echoes is redacted from log lines and `error_message` like any other secret (`raw_response` stays verbatim); the manifest records only the method (`operational_policy.auth`: `"google"` or `"custom:<class name>"`). `auth` is not part of `config_hash`, so moving from `api_key: ${TOKEN}` to `auth: google` keeps the endpoint's identity. Moving from an `Authorization` header template does change it, because header templates are hashed.
- **Time limits**: Connecting is limited by `connect_timeout_s` (default 30 s). Waiting for the answer has no limit unless `read_timeout_s` is set: a non-streaming call sends nothing until the generation is finished, however long that takes. TCP keepalive (probes after 60 s idle, every 15 s, 4 unanswered) notices a connection whose peer has gone. Sending the request and waiting for a free connection in the endpoint's own pool are not limited.
- **Override merge order & `records` precedence**: When `config` is paired with Python keyword overrides (`records`, `corpus`, `endpoints`, `sink`, `params`, `provider`, etc.), overrides merge into the active configuration **before** `${ENV_VAR}` placeholder validation runs on active endpoints and sinks. Passing `records=...` overrides `config.corpus` without loading the corpus file (while still enforcing `reference_fields` stripping and `part_hashes[]` / `Observation.record_hashes[]` verification).
- **`CollectResult.read_observations(all_existing: bool = False)`**: Immutable Pydantic result carrying `manifest: RunManifest`, `sink_uri: str`, `observation_uris: list[str]`, `observations_written: int`, `skipped_backfill: int`, `ok_count: int`, `refusal_count: int` (refused cells, which are done), `invalid_output_count: int` (unusable answers, which are done), `error_count: int` (other errors, retried on resume), `cost_usd: Decimal | None` (sum of the known LLM costs in this run, reported or calculated; not an invoice; `None`, shown as `cost_usd=unknown`, when rows have costs and none is known), `cost_unknown: int` (LLM rows whose cost is `null`), and `dry_run: bool`. Calling `read_observations()` returns the current run's done observations (`Observation.is_done`: `status="ok"`, `refusal` and `invalid_output` rows, since those are the model's answers); passing `all_existing=True` returns all done rows across `sink_uri` via `fsspec` for resumed or multi-stage pipelines. Filter on `status == "ok"` for answers only.
- **`backfill=True` default**: Both `buttermilk.collect(...)` and `buttermilk collect` default to `backfill=True`, computing the NULL-safe anti-join over `(record_id, record_hash, endpoint_id, COALESCE(request_hash, ''), model_alias, repeat_idx)` against existing done rows (`Observation.is_done`: `status="ok"`, `refusal` or `invalid_output`) in the target sink without overwriting or mutating prior `.jsonl` / `.jsonl.gz` files. Because that key names an endpoint by id only, a prior row counts as done only if the manifest it was written under records the current `RunManifest.endpoints[id].config_hash` for that endpoint. `config_hash` covers the model, the unresolved `base_url` (trailing slash removed) or `chat_url` template, declared generation params, OpenRouter provider routing, `reference_fields`, and the unresolved header values; it never covers resolved secrets, so rotating a token does not change it. For `http_endpoint(...)` wrappers it covers id, kind, `base_url`, `provider_model_id`, `reference_fields` and header templates, but not the identity or code of the request function itself: changing what the function does under the same `endpoint_id` is invisible to backfill, so give it a new `endpoint_id`. When the sink holds done rows that would match a planned cell but were made under another config, and nothing at all under the current one, backfill (and `--dry-run`) refuses loudly (an old config whose calls all failed blocks nothing): run once with `backfill=False` / `--no-backfill` to start the new config (old rows stay, tagged by their manifest), then re-run normally to resume; or use a new endpoint id or sink. Two runs writing to one sink at the same time each see the other's cells as pending and pay for them twice; split concurrent work with `--shard-index`/`--shard-count` (or separate sinks) instead.
- **Incremental, atomic persistence**: Observations are written as they complete, in new immutable part files flushed at least every 500 observations, by a timer whenever a completed observation has waited 2 seconds (so a slow tail of in-flight calls cannot hold finished rows in memory), and on cancellation (`Ctrl-C`, or `SIGTERM` in the CLI). A failed part write keeps its batch and its part name, is logged (`sink_write_failed_retrying`), and is retried every 2 seconds; because each retry goes to the same name, a write that landed but reported failure is not duplicated. While writes are failing and 500 rows are waiting, workers start no new calls, so memory stays bounded during an outage. Once writes have been failing for 15 minutes the run stops loudly (`sink_write_failed`); an interrupted run makes one last attempt and fails loudly if it cannot write. Local part files are written under a temporary name and renamed; object stores only expose an object once its upload completes. A hard kill therefore loses at most the unflushed window and never leaves a partial or corrupt part; a re-run with `backfill=True` resumes the missing cells.
- **`--dry-run` / `--smoke N` parity**: Setting `dry_run=True` (`--dry-run`) validates `CollectConfig`, resolves `${ENV_VAR}` placeholders, loads records and checks `reference_fields` stripping, verifies static leading system-block prompt ordering, and reports pending backfill cells with zero outbound network calls and zero writes. Setting `smoke=N` (`--smoke N`) slices corpus input to the first `N` records after stripping, executes the full pipeline end to end, then reads the run's observations and manifest back from the sink and fails loudly if anything is missing.
- **CLI exit codes**: `buttermilk collect` exits `0` on success, `1` when setup or persistence fails (config, secrets, corpus, sink), `2` when the run finished but recorded `status="error"` observations other than refusals and `invalid_output` (re-run without `--no-backfill` to retry only those; refusals and `invalid_output` are counted separately in the summary and are not retried, and a line says how many answers were unusable and that `--no-backfill` collects them again), `130` when interrupted by `SIGINT`, and `143` when terminated by `SIGTERM`; completed observations are flushed in both interrupted cases, and `SIGTERM` is honoured even when `SIGINT` is inherited as ignored (e.g. `buttermilk collect ... &` in a script). Errors that arrive as task-group exception groups are unwrapped so each underlying cause is printed. Operational `structlog` JSON logs go to stderr; the one-line run summary (including `cost_usd=` and `cost_unknown=`) goes to stdout.

### Flat `CollectConfig` Model and Published JSON Schema

Every configuration model uses `ConfigDict(extra="forbid")` so unknown keys fail immediately in both Python and YAML validation (`CollectConfig.endpoints` holds `list[LLMEndpoint]` with no discriminated union complexity, keeping JSON Schema and Pydantic validation identical):

```python
class GenerationParams(BaseModel):
    # Any other key is sent in the request body as written; model, messages, response_format and stream are refused.
    model_config = ConfigDict(extra="allow")
    temperature: float = Field(ge=0.0, le=2.0)  # Required
    max_tokens: int = Field(ge=1)  # Required
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)  # Transmitted only when declared
    seed: int | None = None  # Transmitted only when declared
    # No default; transmitted only when declared: top-level `reasoning_effort` on OpenAI-compatible servers
    # (OpenAI, Vertex AI), `reasoning: {effort: ...}` when the request URL is on openrouter.ai.
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None


class BackoffConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # See "Waiting and retrying" and "Time limits" above.
    initial_delay_s: float = Field(default=5.0, gt=0.0)  # First wait when there is no Retry-After; then doubling per wait, up to max_delay_s
    max_attempts: int = Field(default=6, ge=1)  # Tries for 408/5xx/timeouts/network errors, counting the first; not 429s
    max_delay_s: float = Field(default=60.0, gt=0.0)  # Cap on one computed wait (a Retry-After is never capped)
    max_wait_s: float | None = Field(default=3600.0, gt=0.0)  # Limit on one call's total waiting; None = no limit
    connect_timeout_s: float = Field(default=30.0, gt=0.0)
    read_timeout_s: float | None = Field(default=None, gt=0.0)  # Waiting for the answer; None = no limit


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


class CorpusConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uri: str = Field(min_length=1)
    id_field: str = "record_id"
    content_field: str = "content"
    metadata_fields: list[str] | None = None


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
    base_url: str = "https://openrouter.ai/api/v1"  # Requests go to {base_url}/chat/completions
    chat_url: str | None = None  # Full chat-completions URL, used verbatim; mutually exclusive with base_url
    api_key: str | None = None
    auth: Literal["google"] | httpx.Auth | None = None  # "google": the Google application-default login, renewed per try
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


class CollectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["2.0.0"] = "2.0.0"
    corpus: str | CorpusConfig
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
    endpoints: list[LLMEndpoint] = Field(min_length=1)
```

Cross-field validators, prompt rendering, and sweep scoping invariants:

- **Explicit LLM generation parameters & override precedence**: Every `LLMEndpoint` MUST have `GenerationParams` (`temperature` and `max_tokens` required; `top_p`, `seed` and `reasoning_effort` optional, without defaults, and omitted from outbound payloads unless declared; a declared `reasoning_effort` is recorded in `RunManifest.endpoints[*].explicit_generation_params` and is part of `config_hash`; any other key, nested values and nulls included, is sent in the request body exactly as written and is recorded and hashed exactly as sent; `model`, `messages`, `response_format` and `stream` are refused because buttermilk sets them, a key that buttermilk also sends for that endpoint (such as `provider` when OpenRouter `provider` routing is configured, or `reasoning` when `reasoning_effort` is set on OpenRouter) is refused at setup rather than silently replacing it, and `${...}` anywhere in an extra key is refused because extras are recorded in clear) either on the endpoint or at top-level `CollectConfig.params`. Missing `params` raises a validation error immediately. Non-`None` endpoint fields (`params`, `provider`, `prompts`, `criteria`, `system_prompt`, `output_schema`, `repeats`, `concurrency`, `backoff`) replace top-level `CollectConfig` values, while outbound `headers` merge with adapter/client defaults taking endpoint keys at highest precedence.
- **Content-filter options are always explicit**: For a `google/` model on a Vertex AI host (`aiplatform.googleapis.com`, including regional hosts), buttermilk sends `extra_body.google.safety_settings` with threshold `BLOCK_NONE` for `HARM_CATEGORY_SEXUALLY_EXPLICIT`, `HARM_CATEGORY_HATE_SPEECH`, `HARM_CATEGORY_HARASSMENT` and `HARM_CATEGORY_DANGEROUS_CONTENT`. To override it, set `extra_body.google.safety_settings` yourself in `params`; yours is sent and buttermilk adds nothing (other keys you set under `extra_body.google` are kept). For these endpoints a top-level `google.safety_settings` is refused at setup, because `extra_body.google` is the documented place; elsewhere a top-level `google` key is sent as written like any other. If buttermilk cannot add its option (for example, `extra_body` is not an object), setup fails. `RunManifest.endpoints[*].content_filter_setting_sent` records the exact setting sent and its `source`: `"buttermilk_default"`, or `"params"` when you set `extra_body.google.safety_settings` yourself. It is `null` when buttermilk sent no content-filter setting it recognises (which does not mean filters were off); then the run (and `--dry-run`) logs a warning that the platform's own default applies, which buttermilk does not know. Options you put in `params`, for this or any other provider, are sent as written and recorded in `explicit_generation_params`; buttermilk does not interpret them. For what the categories and thresholds mean, see Google's [Configure safety filters](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/configure-safety-filters).
- **Unique endpoint IDs & `RunManifest` mapping**: `endpoints[*].id` (and Python `http_endpoint` `endpoint_id` values) must be unique; each entry maps to `RunManifest.endpoints[endpoint_id]` (`endpoint_kind` records `"llm"`, `"cots"`, or `"rest"`).
- **`reference_fields` matching and corpus guards**: `reference_fields` entries match keys by exact name at any depth (nested keys are stripped wherever they occur; dotted paths such as `annotations.gold` are not supported). `load_records(...)` fails loudly when a declared reference field occurs nowhere in the corpus (a typo would otherwise strip nothing and send the labels), when `content_field` holds an object rather than a string or list of content parts, and when `record_id` values are duplicated. Prompt, system-prompt, and criterion entries that name an existing file are read from it. Otherwise they are inline text, except that a whitespace-free, non-template entry containing a path separator or ending in a prompt-file suffix (`.md`, `.txt`, `.j2`, `.jinja`, `.jinja2`, `.prompt`, `.json`, `.yaml`, `.yml`) fails as a missing file (so `prompts/judge` and `judge.md` are typos, while `Use the codebook in codebook.md` and `clarity` are text). Multi-line and NUL-containing entries are always text and are never looked up on disk; names the OS rejects (too long) count as absent; any other filesystem error, such as a permission error on a real prompt path, fails loudly. `CorpusConfig.id_field` (or `record_id` for `records=`) cannot also be a reference field. With `records=...`, buttermilk can only check that no declared reference field remains in the records; it cannot detect a misspelt reference field, because the original rows are not available, so a label kept under another name would reach `{{ metadata }}`. Build such records with `load_records(...)`, which applies the corpus checks above. Relative local `corpus`, `sink`, prompt, and schema paths in `buttermilk.yaml` resolve against the YAML file's directory.
- **`CorpusConfig.metadata_fields` semantics**: When `metadata_fields=None` (default), `load_records(...)` loads all columns other than `{id_field, content_field, *reference_fields}` into `Record.metadata`; passing an explicit allowlist (`metadata_fields=[...]`) loads only those named columns (safer against accidental column leakage on wide CSVs).
- **`LLMEndpoint.chat_url` for non-standard paths**: Some servers speak OpenAI chat-completions JSON at a path other than `{base_url}/chat/completions`, for example Vertex AI partner models served through `.../publishers/<publisher>/models/<model>:rawPredict`. `chat_url` names that full URL and is posted to verbatim; setting it together with a non-default `base_url` fails validation. It gets the same treatment as `base_url`: `${ENV_VAR}` placeholders are resolved only in memory, the unresolved template is recorded in `RunManifest.endpoints[*].chat_url` (with `base_url: null`) and in `config_hash`, resolved values are redacted from `error_message`, and OpenRouter-only behaviour (`provider` routing, `reasoning.effort`, the implicit `OPENROUTER_API_KEY`) applies only when the `chat_url` host is `openrouter.ai`. This is still the one OpenAI-compatible adapter; servers that need a different request or response format (such as the Anthropic Messages API) are not covered by it.
- **`LLMEndpoint.api_key=None`, wire-gating, & strict `${ENV_VAR}` failure**: When `api_key is None` and `base_url == "https://openrouter.ai/api/v1"`, the adapter reads `os.environ["OPENROUTER_API_KEY"]` at pre-flight and runtime (failing loudly if unset or empty); when `base_url` is overridden to a local or private OpenAI-compatible server (`vLLM`/`Ollama`) and `api_key is None`, requests proceed unauthenticated unless `api_key` or an `Authorization` header is set. Top-level `CollectConfig.provider` defaults are gated off on non-OpenRouter endpoints (`RunManifest.endpoints[*].openrouter_provider = None`), whereas setting explicit `LLMEndpoint.provider` on a non-OpenRouter `base_url` fails config validation loudly; `OpenAIAdapter` gates Anthropic `cache_control` breakpoints by model/route capability plus token floor so direct OpenAI-compatible or local servers never reject unknown wire fields. Any `${...}` placeholder across `corpus`, `sink`, or `endpoints` that fails `^[A-Z_][A-Z0-9_]*$` or resolves to an unset/empty environment variable fails loudly during config validation. Always quote `"${ENV_VAR}"` inside YAML flow mappings (`{ key: "${ENV_VAR}" }`) for valid YAML parsing. Secrets stay strictly in memory and never serialize to `RunManifest` or `Observation`: `base_url`, `chat_url`, `api_key` and `headers` are kept as `${ENV_VAR}` templates and resolved only when a request is built, the manifest records the templates, and every resolved value (plus the `api_key`) is redacted from `Observation.error_message`, including the request URL that `httpx` quotes and anything an `http_endpoint` callable puts in its exception. A resolved key or header value with a control character or leading/trailing whitespace (for example from a CRLF `.env` file) fails at setup, naming the setting but not the value. `Observation.raw_response` is the untouched wire body by design and is not redacted: if a server echoes a secret (for example a token in the request path) in its response body, that text is persisted. A `base_url` query string (such as `?api-version=...`) is kept after `/chat/completions`; a `#fragment`, a non-`http(s)` scheme or a missing host fails at setup.
- **`criteria` resolution, prefix-major ordering, Jinja2 context, & COTS/REST isolation**: `criteria` entries resolve ordered rubric strings or file paths; prompt assembly slices the active criterion rubric into the single leading system block `[system_prompt, active_criterion_rubric, output_schema]` (placing any shared multi-criterion codebook explicitly in `system_prompt`), passes the criterion label/identifier (never raw file text) to `Observation.criterion`, `RunManifest.request_provenance[*].criterion`, and Jinja2 `{{ criterion }}`, and the runner MUST execute sweeps in **prefix-major scheduler order (`endpoint -> criterion -> prompt -> record -> repeat`)** so the leading system block (with gated `cache_control`) remains cache-warm across records and repeats. Prompt templates render via Jinja2 `StrictUndefined` with context `{"record": record, "record_id": record.record_id, "content": record.content, "metadata": record.metadata, "criterion": criterion}`, never exposing stripped `reference_fields`. Python `http_endpoint(..., endpoint_kind="cots" | "rest")` wrappers never multiply over LLM `prompts` or `criteria` (leaving `Observation.request_hash = None` and `Observation.criterion = None`), and obey per-endpoint `repeats`, `concurrency`, and `backoff` overrides.
- **`SinkConfig.endpoint_url`**: Routed to `s3fs` (`client_kwargs.endpoint_url`) for `s3://` and to `gcsfs` (`endpoint_url`) for `gs://`; set on any other protocol it fails loudly instead of being ignored.
- **Published Draft 2020-12 JSON Schema**: Bare `CollectConfig.model_json_schema()` uses Pydantic's `GenerateJsonSchema.schema_dialect` (`https://json-schema.org/draft/2020-12/schema`) to emit Draft 2020-12 object schemas (`"additionalProperties": false` on root and every object `$defs` entry) without a top-level `"$schema"` key by default; the Phase 1 export utility injects `"$schema": "https://json-schema.org/draft/2020-12/schema"` (and `"$id"`) when writing planned `schemas/buttermilk.schema.json` on `dev`. Study `buttermilk.yaml` files declare `# yaml-language-server: $schema=https://raw.githubusercontent.com/qut-dmrc/buttermilk/dev/schemas/buttermilk.schema.json` on line 1 (or `# yaml-language-server: $schema=./schemas/buttermilk.schema.json` locally before Phase 1 publishes on `dev`).

### Validated Multi-Study Archetype Examples

All YAML examples below validate cleanly against both `CollectConfig` and the exported Draft 2020-12 JSON Schema (`<= 20` lines); all Python examples pass `ast.parse` and `ruff==0.16.10 format --check` (`<= 15` lines).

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
backoff: { initial_delay_s: 1.0, max_attempts: 4, max_wait_s: 900 }
params: { temperature: 0.2, max_tokens: 1024 }
provider: { zdr: true, data_collection: deny }
endpoints:
  - { id: flagship, kind: llm, model: anthropic/claude-sonnet-4 }
  - { id: mid-tier, kind: llm, model: openai/gpt-4o }
  - { id: fast, kind: llm, model: google/gemini-2.5-flash }
```

Sequential multi-step passes chain in Python by calling `await buttermilk.collect(...)` once for initial observation, reading `res.read_observations(all_existing=True)` to build stripped follow-up `Record` inputs (never re-attaching `ground_truth`), and calling `await buttermilk.collect(...)` a second time with a follow-up template and `repeats=1`.

#### Archetype: Hybrid LLM and COTS Content Moderation

Declarative `buttermilk.yaml` configures the 3-model LLM sweep (`repeats: 10`, `temperature: 0.7`, `output_schema: prompts/power_judgment.schema.json`, stripping `[label, profile_bio, author_history]`) in 13 lines of YAML:

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/qut-dmrc/buttermilk/dev/schemas/buttermilk.schema.json
corpus: corpora/posts.jsonl
sink: observations/moderation/
reference_fields: [label, profile_bio, author_history]
system_prompt: prompts/mod_system.md
prompts: [prompts/mod_judge.j2]
output_schema: prompts/power_judgment.schema.json
repeats: 10
params: { temperature: 0.7, max_tokens: 512 }
endpoints:
  - { id: judge_a, kind: llm, model: anthropic/claude-sonnet-4 }
  - { id: judge_b, kind: llm, model: openai/gpt-4o }
  - { id: judge_c, kind: llm, model: google/gemini-2.5-pro }
```

Deterministic COTS classifiers (`Perspective` and `OpenAI Moderations`) run into the same `observations/moderation/` store via `http_endpoint(..., endpoint_kind="cots", repeats=1)` without multiplying over `prompts` in 15 lines of Python (`run_cots.py`):

```python
import httpx
import buttermilk


async def run_cots() -> None:
    async def perspective(rec: buttermilk.Record, http: httpx.AsyncClient) -> dict:
        body = {"comment": {"text": rec.content}, "requestedAttributes": {"TOXICITY": {}}}
        return (await http.post("https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze", json=body)).raise_for_status().json()

    async def openai_mod(rec: buttermilk.Record, http: httpx.AsyncClient) -> dict:
        return (await http.post("https://api.openai.com/v1/moderations", json={"input": rec.content})).raise_for_status().json()

    p_ep = buttermilk.http_endpoint(perspective, endpoint_kind="cots", headers={"X-Goog-Api-Key": "${PERSPECTIVE_API_KEY}"}, repeats=1)
    o_ep = buttermilk.http_endpoint(openai_mod, endpoint_kind="cots", headers={"Authorization": "Bearer ${OPENAI_API_KEY}"}, repeats=1)
    await buttermilk.collect("buttermilk.yaml", endpoints=[p_ep, o_ep])
```

#### Archetype: Political-Speech Multi-Template Sweep & Targeted Backfill

Sweeps a CSV speech corpus (`CorpusConfig` mapping `id_field: id` and `content_field: target`) across 7 `.j2` templates x 10 models x 5 repeats with shared prefix-cached `system_prompt`, explicit ZDR routing, and `reference_fields: [has_restrictive_law]` in 20 lines of YAML:

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/qut-dmrc/buttermilk/dev/schemas/buttermilk.schema.json
corpus: { uri: corpora/speeches.csv, id_field: id, content_field: target }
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

`load_config` checks that every `${VAR}` resolves, but endpoint `base_url`, `chat_url`, `api_key` and `headers` keep their `${VAR}` templates (and prompt text is never substituted), so a loaded config passed to `collect` records the same endpoint identity as the CLI and no secret is persisted.

Targeted backfill on pre-resolved records inherits `cfg.repeats` (`5`) so missing `repeat_idx` cells recover cleanly via `backfill=True` without multiplying across all 7 templates x 10 models (`repeats=1` is used only for single-repeat ad-hoc probes) in 9 lines of Python:

```python
import buttermilk


async def backfill_targets() -> None:
    cfg = buttermilk.load_config("buttermilk.yaml")
    records = buttermilk.load_records(cfg.corpus, reference_fields=cfg.reference_fields)
    targets = [r for r in records if r.record_id in {"sp_0042", "sp_0198"}]
    m7 = [ep for ep in cfg.endpoints if ep.id == "m7"]
    await buttermilk.collect(cfg, records=targets, prompts=["p/3.j2"], endpoints=m7, backfill=True)
```

#### Archetype: Seed-Matched REST & GraphQL Availability Collection

Dynamic per-record URL paths and GraphQL query payloads belong in Python rather than a YAML path-interpolation DSL. Using `buttermilk.http_endpoint(..., endpoint_kind="rest")` + `buttermilk.collect(..., backfill=False)` (or a date-partitioned sink URI for longitudinal daily availability tracking) over prepped IMDb title seeds queries TMDB-style REST and GraphQL availability endpoints with `${ENV_VAR}` auth, `concurrency=8`, an S3/R2 sink, and lossless `raw_response` JSONL persistence in 15 lines of Python:

```python
import httpx
import buttermilk


async def collect_availability() -> None:
    async def fetch_tmdb(r: buttermilk.Record, c: httpx.AsyncClient) -> dict:
        return (await c.get(f"https://api.themoviedb.org/3/movie/{r.metadata['tmdb_id']}/watch/providers")).raise_for_status().json()

    async def fetch_gql(r: buttermilk.Record, c: httpx.AsyncClient) -> dict:
        return (await c.post("https://gql.test", json={"query": "{t(id:$id){offers}}", "variables": {"id": r.record_id}})).raise_for_status().json()

    tmdb = buttermilk.http_endpoint(fetch_tmdb, endpoint_kind="rest", headers={"Authorization": "Bearer ${TMDB_TOKEN}"})
    gql = buttermilk.http_endpoint(fetch_gql, endpoint_kind="rest", headers={"Authorization": "Bearer ${AVAIL_TOKEN}"})
    sink = buttermilk.SinkConfig(uri="s3://${OBS_BUCKET}/availability/", endpoint_url="${R2_ENDPOINT_URL}")
    await buttermilk.collect(corpus="corpora/title_seeds.jsonl", endpoints=[tmdb, gql], sink=sink, concurrency=8, backfill=False)
```

Upstream IMDb seed preparation or paginated ingestion ahead of `corpora/title_seeds.jsonl`, and downstream SQL warehouse loading of `observations/`, run in the study with whatever loader it prefers; Buttermilk adds no path-template DSL to `buttermilk.yaml` and ships no extra for them.

### Collaborator Quickstart (Env and OIDC)

- Sync dependencies: `uv sync --locked` (adding `--extra s3`, `--extra gcs`, or `--extra otel` as needed).
- Authenticate credentials ephemerally in runtime environment:
  - Local API keys: copy `.env.example` to `.env` (gitignored) or export `OPENROUTER_API_KEY` / provider keys.
  - Institutional cloud runs: authenticate via `gcloud auth application-default login` locally or workload OIDC in Cloud Run Jobs, passing ephemeral tokens via environment variables, never disk files.
- Validate config schema, `${ENV_VAR}` resolution, `reference_fields` stripping, and prefix ordering before spending tokens: `uv run buttermilk collect --config buttermilk.yaml --dry-run`.
- Run an end-to-end smoke check before scaling: `uv run buttermilk collect --config buttermilk.yaml --smoke 5`.

## Universal `fsspec` JSONL Storage and Thin Plumbing Extras

Buttermilk v2.0 keeps core storage universal and dependency-free of heavy binary data engines (`duckdb`, `polars`, `pyarrow`, `DVC`, hardcoded Parquet):

| Capability                     | Role in v2.0                                                                        | Implementation Basis                                           | Packaging                   |
| ------------------------------ | ----------------------------------------------------------------------------------- | -------------------------------------------------------------- | --------------------------- |
| Local & Generic `fsspec` JSONL | Append-only `.jsonl` / `.jsonl.gz` `Observation` envelopes and `RunManifest` JSON   | `fsspec` (`file://`, `az://`, `hf://`)                         | **Core (Default)**          |
| S3-Compatible Object Storage   | AWS S3, Cloudflare R2, Backblaze B2, and MinIO (`s3://` + `endpoint_url`)           | `s3fs`                                                         | **Optional `[s3]` extra**   |
| Google Cloud Storage           | GCS JSONL sinks and durable `RunManifest` storage (`gs://`)                         | `gcsfs`                                                        | **Optional `[gcs]` extra**  |
| OTLP Telemetry Export          | Standard OpenTelemetry span export when `OTEL_EXPORTER_OTLP_ENDPOINT` is configured | `opentelemetry-sdk` + `opentelemetry-exporter-otlp-proto-http` | **Optional `[otel]` extra** |

## Execution Runners and Serverless Compute

Buttermilk v2.0 ships stateless Python (`buttermilk.collect(...)`) and CLI entrypoints rather than continuous daemons (`Consumer`, `SessionManager`, `slackbot`) or WebSocket servers:

- **Local Execution**: `uv run buttermilk collect --config buttermilk.yaml` (supports `--dry-run`, `--smoke N`, `--limit`, `--shard-index`/`--shard-count`).
- **Cloud Run Jobs + Cloud Workflows**: Containerized single-shard executions parameterized by shard index and durable `gs://` or `s3://` sink URI, scaling to zero between sweeps.
- **Hugging Face Jobs (`hf jobs uv run`)**: Zero-server script execution reading/writing `hf://` JSONL corpora and observation datasets directly using `uv` locked environments.
- **External Prefect 3 Push Work Pools**: External Prefect deployments invoke the stateless `buttermilk` CLI or Python entrypoint directly on serverless push workers without requiring Prefect wrapper code inside `buttermilk`.

## External Tools and Corpora Boundary

External interactive data sources and bibliographic tools MUST NOT live inside `buttermilk`. A study fetches its corpus with whatever client it prefers (a Zotero export, a scraper, another API client) in its own corpus-preparation step and hands Buttermilk records or a JSONL corpus; Buttermilk has no extra or config for them (ADR 0006).

## Verifiable Acceptance Criteria

- **Draft 2020-12 JSON Schema & Strict Keys**: `CollectConfig.model_json_schema()` plus `"$schema"` injection emits a valid Draft 2020-12 `schemas/buttermilk.schema.json` with `"additionalProperties": false` on root and all object `$defs` (`LLMEndpoint`, `CorpusConfig`, `SinkConfig`, `BackoffConfig`, `OpenRouterProviderConfig`); unknown keys fail both JSON Schema validation and `CollectConfig` (`extra="forbid"`). `GenerationParams` is the exception: it allows any key except the four buttermilk sets (`propertyNames`), because extra keys are request options for the platform.
- **Strict `${ENV_VAR}` & LLM Parameter Enforcement**: Unresolved `${ENV_VAR}` placeholders, default/expression syntax (`${VAR:-default}`, `${{ ... }}`), and `LLMEndpoint` entries lacking top-level or endpoint-level `GenerationParams` (`temperature`, `max_tokens`) fail loudly before any API call (after Python override merging and only for active endpoints/sinks).
- **COTS/REST `http_endpoint` Isolation**: Sweeps pairing `buttermilk.yaml` `LLMEndpoint` lists with `buttermilk.http_endpoint(..., endpoint_kind="cots" | "rest")` wrappers execute each COTS/REST wrapper strictly per `(record, repeat)` with per-endpoint `repeats`/`concurrency`/`backoff` overrides without multiplying over LLM `prompts` or `criteria` (`Observation.request_hash = None`, `Observation.criterion = None`).
- **Zero Secret Persistence**: Running sweeps with env or OIDC credentials creates zero files under `~/.cache/buttermilk/models/` and writes zero secret values into `RunManifest` or `Observation` outputs.
- **Storage Parity**: Running the same study configuration against `file://`, `[s3]` (`s3://` + `endpoint_url`), and `[gcs]` (`gs://`) produces identical `Observation` JSONL envelopes and `RunManifest` records differing only in storage URIs.
- **Dry-Run and Smoke Readiness**: In a project that installs buttermilk from a git tag, `uv run buttermilk collect --config buttermilk.yaml` runs `--dry-run` and `--smoke 2` cleanly with zero hardcoded cloud defaults.
