# Observation and Run Manifest Schema Specification

- **Status**: Target Specification (v2.0)
- **Schema Version**: `2.0.0`

## Design Goals

Every observation emitted by Buttermilk v2.0 must be self-describing, append-only, verifiable against its stripped input stimulus and request/template provenance hashes, attributable to its resolved endpoint and OpenRouter routing (`provider`/`zdr`), and queryable across heterogeneous APIs (LLM/omnimodal endpoints, external COTS moderation APIs, and REST/GraphQL data sources) without consulting operational trace logs.

## Canonical Entities

### `Record` (Input Corpus Unit)

Records represent immutable corpus items supplied by a study repository. Input preparation MUST strip any configured `reference_fields` BEFORE constructing outbound payloads or calling external APIs.

| Field                | Type                       | Required | Constraints / Notes                                                                                                      |
| -------------------- | -------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------ |
| `record_id`          | `str`                      | Yes      | Stable study-assigned identifier; non-empty                                                                              |
| `record_hash`        | `str`                      | Yes      | SHA-256 hex digest of canonical serialized stripped record (auto-derived in Python `Record(record_id=..., content=...)`) |
| `part_hashes`        | `list[RecordHashEntry]`    | Yes      | Non-empty list (`{part_id, content_type, sha256}`) of stripped stimulus parts (auto-derived if omitted in Python)        |
| `content`            | `str \| list[ContentPart]` | Yes      | Normalized text and/or typed multimodal parts (`text`, `image_ref`, `chunk_offset`)                                      |
| `source_uri`         | `str \| None`              | No       | Originating corpus URI (e.g., `file://`, `s3://`, `gs://`, `az://`, `hf://`)                                             |
| `metadata`           | `dict[str, Any]`           | Yes      | Non-label corpus metadata (date, jurisdiction, speaker, chunk index); defaults to `{}` in programmatic `Record(...)`     |
| `reference_excluded` | `bool`                     | Yes      | Always `true` (default `True` in programmatic `Record(...)`); fails loudly if configured `reference_fields` leak         |

### `RunManifest` (Immutable Execution Header)

Written once to the durable `fsspec` sink (`manifests/manifest_<manifest_id>.json`) before executing `--smoke` or full sweeps.

| Field                | Type                            | Required | Constraints / Notes                                                                                                                                                                                                                                                                                                                                |
| -------------------- | ------------------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`     | `str`                           | Yes      | SemVer (`"2.0.0"`)                                                                                                                                                                                                                                                                                                                                 |
| `manifest_id`        | `str`                           | Yes      | Deterministic UUIDv7 or content-addressed ID                                                                                                                                                                                                                                                                                                       |
| `run_id`             | `str`                           | Yes      | Unique execution identifier linking all emitted observations                                                                                                                                                                                                                                                                                       |
| `created_at`         | `datetime`                      | Yes      | UTC ISO-8601 timestamp                                                                                                                                                                                                                                                                                                                             |
| `buttermilk_version` | `str`                           | Yes      | Installed `buttermilk` package version                                                                                                                                                                                                                                                                                                             |
| `study_git_sha`      | `str`                           | Yes      | Study repository HEAD commit (or explicit dirty flag)                                                                                                                                                                                                                                                                                              |
| `uv_lock_hash`       | `str`                           | Yes      | SHA-256 of study `uv.lock`                                                                                                                                                                                                                                                                                                                         |
| `endpoints`          | `dict[str, ResolvedEndpoint]`   | Yes      | Map of endpoint ID to `{endpoint_kind, adapter, base_url (nullable for dynamic callables and for chat_url endpoints), chat_url (nullable; the full chat-completions URL template when set), model_or_path, openrouter_provider (None on non-OpenRouter endpoints), explicit_generation_params, reference_fields, operational_policy, config_hash}` |
| `request_provenance` | `dict[str, ProvenanceSnapshot]` | Yes      | Map of `request_hash` to `{prompt_id, criterion, resolved_system_block_hash, prompt_template_hash, output_schema_hash}` over the unrendered `(resolved_system_block, prompt_template, criterion, output_schema)` tuple                                                                                                                             |
| `execution_env`      | `ExecutionEnvMetadata`          | Yes      | Runner type (`local`, `cloud_run_job`, `hf_job`, `prefect_push`), operational `concurrency`/`backoff` policy, Python version, OS, CLI flags                                                                                                                                                                                                        |

**No Secret Leakage**: `RunManifest` records `base_url` / `chat_url` as unresolved `${ENV_VAR}` templates, model/endpoint identifiers, and OpenRouter `provider`/`zdr` routing ONLY -- never API keys, bearer tokens, or resolved `${ENV_VAR}` values. `config_hash` is computed over the same templates (plus unresolved header values), so rotating a credential does not change an endpoint's identity.

### `Observation` (Append-Only JSONL Envelope)

Persisted as append-only `.jsonl` / `.jsonl.gz` envelopes via `fsspec` (`observations/run_id=<run_id>/part-<shard>.jsonl.gz`), and optionally loaded into SQL warehouses via `[dlt]` with `raw_response` typed as `data_type="json"`.

| Field               | Type                                         | Required    | Constraints / Notes                                                                                                                                                                                                             |
| ------------------- | -------------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`    | `str`                                        | Yes         | SemVer (`"2.0.0"`)                                                                                                                                                                                                              |
| `observation_id`    | `str`                                        | Yes         | Unique per emitted envelope                                                                                                                                                                                                     |
| `run_id`            | `str`                                        | Yes         | Foreign key to `RunManifest.run_id`                                                                                                                                                                                             |
| `manifest_id`       | `str`                                        | Yes         | Foreign key to `RunManifest.manifest_id`                                                                                                                                                                                        |
| `record_id`         | `str`                                        | Yes         | Primary or deterministic composite identifier (`record_a` or sorted paired ID key)                                                                                                                                              |
| `record_hash`       | `str`                                        | Yes         | SHA-256 of canonical stripped record, or SHA-256 of sorted `(record_id, record_hash)` pairs for paired comparisons                                                                                                              |
| `record_hashes`     | `list[ObservationRecordRef]`                 | Yes         | Ordered/role-tagged list (`{record_id, record_hash, role}`); length `1` for single-record and `>= 2` for paired/multi-record comparisons                                                                                        |
| `endpoint_id`       | `str`                                        | Yes         | Configured endpoint ID (`ep.id` in YAML or `http_endpoint` `endpoint_id`)                                                                                                                                                       |
| `endpoint_kind`     | `Literal["llm", "cots", "rest"]`             | Yes         | Discriminator for downstream staging                                                                                                                                                                                            |
| `model_alias`       | `str`                                        | Yes         | Study-configured logical alias (`ep.id`, explicit `model_alias`, or COTS/REST endpoint ID)                                                                                                                                      |
| `provider_model_id` | `str`                                        | Yes         | Concrete model/endpoint identifier or API version (defaults to `endpoint_id` on `http_endpoint` when omitted)                                                                                                                   |
| `prompt_id`         | `str \| None`                                | No          | Prompt template path or name when prompt-driven; `None` for `"cots"`/`"rest"` endpoints                                                                                                                                         |
| `criterion`         | `str \| None`                                | No          | Active criterion label/identifier (never raw file text) when an LLM `criteria` sweep is active; `None` for `"cots"`/`"rest"`                                                                                                    |
| `request_hash`      | `str \| None`                                | Conditional | SHA-256 of the unrendered `(resolved_system_block, prompt_template, criterion, output_schema)` tuple for `"llm"` calls (joins 1:1 with `RunManifest.request_provenance` across records); `None` for `"cots"`/`"rest"` endpoints |
| `repeat_idx`        | `int`                                        | Yes         | Non-negative repetition index (`>= 0`)                                                                                                                                                                                          |
| `attempt`           | `int`                                        | Yes         | Attempt counter (`>= 1`)                                                                                                                                                                                                        |
| `status`            | `Literal["ok", "error"]`                     | Yes         | Strict binary completion state                                                                                                                                                                                                  |
| `raw_response`      | `dict[str, Any] \| list[Any] \| str \| None` | Conditional | **Untouched wire JSON response** by default when HTTP response is received; NEVER stripped or mutated by optional schema validation or cost parsing                                                                             |
| `parsed_output`     | `dict[str, Any] \| None`                     | No          | Optional structured JSON-schema-validated output extracted alongside `raw_response` without mutating `raw_response`                                                                                                             |
| `usage`             | `dict[str, Any] \| None`                     | No          | Optional surfaced LLM token usage and provider-reported cost metadata (never mutates `raw_response`)                                                                                                                            |
| `error_type`        | `str \| None`                                | Conditional | Exception or HTTP error class when `status == "error"`, else `None`                                                                                                                                                             |
| `error_message`     | `str \| None`                                | Conditional | Diagnostic failure detail when `status == "error"`, else `None`                                                                                                                                                                 |
| `latency_ms`        | `int`                                        | Yes         | Wall-clock call duration (`>= 0`)                                                                                                                                                                                               |
| `observed_at`       | `datetime`                                   | Yes         | UTC ISO-8601 timestamp                                                                                                                                                                                                          |

### Verbatim `raw_response` and Non-LLM Provenance Rules

- **Untouched `raw_response` Default**: Every successful HTTP/API call persists the exact wire JSON payload in `raw_response`. Optional JSON-schema validation (`parsed_output`) and usage/cost surfacing (`usage`) run non-destructively alongside `raw_response` and never strip or rewrite it.
- **What counts as an error on a 2xx response**: A 2xx body that is not a JSON object/array, does not parse, carries a top-level `error`, has no `choices`, or carries an error inside `choices[0]` is recorded as `status="error"` with the received body in `raw_response` (as JSON when it parses, otherwise the exact wire text). Empty, truncated (`finish_reason="length"`, with or without a `message` object), and refused completions are real model behaviour and are recorded as `status="ok"` unless structured output was requested and fails to parse or validate. `usage` is surfaced from the body whenever it is present, including on `status="error"` observations, so billed tokens are never dropped from cost accounting.
- **Verbatim means JSON-equal**: `raw_response` is the decoded wire JSON, so it is equal to the wire payload as JSON (`json.loads(wire) == raw_response`), not byte-identical: whitespace and number formatting are not preserved.
- **No Coerced Nulls on Error**: Failed HTTP or schema-validation calls emit `status="error"` with `error_type` and `error_message` (plus any received `raw_response`, including `httpx.HTTPStatusError` response JSON or text fallback captured by `ObservableWrapper`), never coerced empty/null predictions.
- **Non-LLM Endpoints (`cots`, `rest`)**: Study config declares the endpoint alias, `base_url` (nullable for dynamic-URL callables), `provider_model_id` (defaulting to `endpoint_id`), `reference_fields`, and request parameters in `config_hash`. `Observation.request_hash` and `Observation.criterion` are always `None`.

## Backfill Anti-Join Key

Every logical observation cell is uniquely identified by:

`(record_id, record_hash, endpoint_id, COALESCE(request_hash, ''), model_alias, repeat_idx)`

Using `COALESCE(request_hash, '')` guarantees NULL-safe anti-joins when `request_hash` is `None` for fixed COTS or REST/GraphQL endpoints. Existing `.jsonl` / `.jsonl.gz` files are never overwritten or mutated in place; backfills append new part files under the new `run_id`.

## Schema Versioning and Append-Only Rules

- JSONL writers validate every `Observation` envelope against the schema matching `schema_version` before atomic append/write (`part-<uuid>.jsonl` or `part-<uuid>.jsonl.gz`, where `<uuid>` is 32 hex characters so parts of a long run cannot collide; sinks written with the earlier 8-hex part names are still read and resumed).
- Additive optional fields increment `schema_version` minor (`2.1.0`); removing, renaming, or changing types increments major (`3.0.0`). Readers reject unknown major versions loudly.

## Verifiable Acceptance Criteria

- **Verbatim `raw_response` Preservation**: Enabling structured JSON-schema validation and LLM usage/cost surfacing populates `parsed_output` and `usage` while leaving `raw_response` JSON-equal to the wire response (`json.loads(wire) == raw_response`).
- **Cross-Consistency Invariant**: Schema validator rejects any envelope with `status="ok"` and `raw_response is None`, or `status="error"` and `error_type is None`.
- **Paired & Single Provenance Parity**: Paired comparison `Observation` envelopes carry distinct entries in `record_hashes[]` (length `>= 2`) matching stripped input records while retaining deterministic composite `record_id` and `record_hash`.
- **NULL-Safe Zero-Mutation Backfill**: Re-running sweeps after partial failure leaves prior `.jsonl` / `.jsonl.gz` files untouched (checksum verified) and executes only missing or errored identity tuples.
