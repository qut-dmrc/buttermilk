# Observation and Run Manifest Schema Specification

- **Status**: Target Specification (v2.0)
- **Schema Version**: `2.0.0`

## 1. Design Goals

Every observation emitted by Buttermilk v2.0 must be self-describing, write-once, verifiable against its input record and prompt bytes, and queryable across heterogeneous producers (LLMs via `pydantic-ai-slim`, embeddings via `fastembed`/`Embedder`, or external COTS models via `ObservationProducer`) without accessing operational trace logs.

## 2. Canonical Entities

### 2.1 `Record` (Input Corpus Unit)

Records represent immutable corpus items supplied by a study repository.

| Field                | Type                       | Required | Constraints / Notes                                                                                    |
| -------------------- | -------------------------- | -------- | ------------------------------------------------------------------------------------------------------ |
| `record_id`          | `str`                      | Yes      | Stable study-assigned identifier; non-empty                                                            |
| `record_hash`        | `str`                      | Yes      | SHA-256 hex digest of canonical serialized content                                                     |
| `content`            | `str \| list[ContentPart]` | Yes      | Normalized text and/or typed multimodal parts (`text`, `image_ref`, `chunk_offset`)                    |
| `source_uri`         | `str \| None`              | No       | Originating corpus URI (e.g., local path, `hf://`, DVC pointer)                                        |
| `metadata`           | `dict[str, Any]`           | Yes      | Non-label corpus metadata (date, jurisdiction, speaker, chunk index)                                   |
| `reference_excluded` | `bool`                     | Yes      | Always `true` when loaded by observation runners; ground-truth labels stay out of observation payloads |

**Blindness Invariant**: Reference labels used for study validity/IRR MUST remain in study-repo tables joined on `(record_id, record_hash)` downstream; prompt assembly NEVER reads ground-truth columns.

### 2.2 `RunManifest` (Immutable Execution Header)

Written once at run initialization before executing `--smoke` or full cells; stored as `manifests/manifest_<manifest_id>.json` alongside Parquet shards.

| Field                | Type                            | Required | Constraints / Notes                                                                                                                                 |
| -------------------- | ------------------------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`     | `str`                           | Yes      | SemVer (`"2.0.0"`)                                                                                                                                  |
| `manifest_id`        | `str`                           | Yes      | Deterministic UUIDv7 or content-addressed ID                                                                                                        |
| `run_id`             | `str`                           | Yes      | Unique execution identifier linking all emitted observations                                                                                        |
| `created_at`         | `datetime`                      | Yes      | UTC ISO-8601 timestamp                                                                                                                              |
| `buttermilk_version` | `str`                           | Yes      | Installed `buttermilk` package version                                                                                                              |
| `study_git_sha`      | `str`                           | Yes      | Study repository HEAD commit (plus `-dirty` rejection or explicit dirty flag)                                                                       |
| `uv_lock_hash`       | `str`                           | Yes      | SHA-256 of study `uv.lock`                                                                                                                          |
| `model_aliases`      | `dict[str, ResolvedModelSpec]`  | Yes      | Mapping of alias -> exact `provider_model_id`, endpoint base, explicit generation params                                                            |
| `prompt_templates`   | `dict[str, PromptSnapshot]`     | Yes      | Template ID, SHA-256 of template source, output Pydantic schema JSON hash                                                                           |
| `pricing_snapshot`   | `dict[str, ModelPriceSnapshot]` | Yes      | Sourced at run start from `genai-prices` and `models.dev` (`input_per_1m`, `output_per_1m`, `cached_read_per_1m`, `snapshot_source`, `captured_at`) |
| `execution_env`      | `ExecutionEnvMetadata`          | Yes      | Runner type (`local`, `cloud_run_job`, `hf_job`, `prefect_push`), Python version, OS, dry-run/smoke flag                                            |

**No Disk Secret Leakage**: `RunManifest` records provider names, model IDs, and endpoint URLs ONLY—never API keys, bearer tokens, or Secret Manager payloads.

### 2.3 `Observation` (Append-Only Research Row)

Persisted as write-once Parquet shards (`observations/run_id=<run_id>/part-<shard>.parquet`).

| Field                | Type                                  | Required    | Constraints / Notes                                                                    |
| -------------------- | ------------------------------------- | ----------- | -------------------------------------------------------------------------------------- |
| `schema_version`     | `str`                                 | Yes         | SemVer (`"2.0.0"`)                                                                     |
| `observation_id`     | `str`                                 | Yes         | Unique per emitted row                                                                 |
| `run_id`             | `str`                                 | Yes         | Foreign key to `RunManifest.run_id`                                                    |
| `manifest_id`        | `str`                                 | Yes         | Foreign key to `RunManifest.manifest_id`                                               |
| `custom_id`          | `str`                                 | Yes         | Deterministic cell key (Section 3)                                                     |
| `record_id`          | `str`                                 | Yes         | Input `Record.record_id`                                                               |
| `record_hash`        | `str`                                 | Yes         | Input `Record.record_hash` at observation time                                         |
| `producer_id`        | `str`                                 | Yes         | Producer identifier (e.g., `pydantic_ai`, `fastembed`, `cots:<name>`)                  |
| `producer_kind`      | `Literal["llm", "cots", "embedding"]` | Yes         | Discriminator for downstream dbt staging                                               |
| `model_alias`        | `str`                                 | Yes         | Study-configured alias from `models.yaml`                                              |
| `provider_model_id`  | `str`                                 | Yes         | Resolved concrete provider identifier                                                  |
| `prompt_hash`        | `str`                                 | Yes         | SHA-256 of template + schema (or config hash for COTS/embeddings)                      |
| `repeat_idx`         | `int`                                 | Yes         | Non-negative repetition index (`>= 0`)                                                 |
| `attempt`            | `int`                                 | Yes         | Attempt counter (`>= 1`)                                                               |
| `status`             | `Literal["ok", "error"]`              | Yes         | Strict binary completion state                                                         |
| `output_json`        | `str \| None`                         | Conditional | Canonical JSON string of Pydantic structured output when `status == "ok"`, else `None` |
| `embedding`          | `list[float] \| None`                 | Conditional | Vector payload for `producer_kind == "embedding"` when `status == "ok"`                |
| `error_type`         | `str \| None`                         | Conditional | Exception class when `status == "error"`, else `None`                                  |
| `error_message`      | `str \| None`                         | Conditional | Diagnostic failure detail when `status == "error"`, else `None`                        |
| `raw_response_ref`   | `str \| None`                         | No          | Optional pointer to unparsed provider response when parsing fails                      |
| `input_tokens`       | `int \| None`                         | No          | Prompt tokens reported by provider                                                     |
| `output_tokens`      | `int \| None`                         | No          | Completion tokens reported by provider                                                 |
| `cached_tokens`      | `int \| None`                         | No          | Cache-read tokens reported by provider                                                 |
| `estimated_cost_usd` | `float \| None`                       | No          | Computed strictly from `RunManifest.pricing_snapshot`                                  |
| `latency_ms`         | `int`                                 | Yes         | Wall-clock call duration (`>= 0`)                                                      |
| `observed_at`        | `datetime`                            | Yes         | UTC ISO-8601 timestamp                                                                 |

## 3. Deterministic `custom_id` & Backfill Anti-Join Key

Batch providers enforce length limits on `custom_id` (commonly 64 characters) while requiring unique per-request attribution across mixed sweeps.

1. **Backfill Identity Tuple**: Every logical observation cell is uniquely identified by: `(record_id, record_hash, producer_id, prompt_hash, model_alias, repeat_idx)`
2. **`custom_id` Derivation**: Compute `sha256` over the canonical UTF-8 pipe-joined identity tuple prefixed with `run_id`, truncated/encoded cleanly as `bm2_<run_prefix>_<24_hex_digest>` (always `<= 64` ASCII chars), and store the exact mapping `(custom_id -> full identity tuple)` in a local pre-submit batch index alongside `RunManifest`.
3. **Bijection Enforcement on Batch Collection**: When collecting provider batch JSONL results:
   - Every response `custom_id` MUST exist in the batch index; unrecognized IDs fail ingestion.
   - Duplicate `custom_id` responses fail ingestion.
   - Missing `custom_id` entries from submitted batches MUST emit explicit `status="error"` observations (`error_type="BatchMissingResponse"`) or fail the batch gate according to strictness settings—never silently skipped.
4. **Anti-Join Backfill Rule**: Before submitting sync or batch jobs, `ObservationSink.existing_keys()` queries valid (`status="ok"`) identity tuples across existing Parquet shards. Submitted cells = `planned_cells - valid_existing_keys`, preventing Cartesian multiplication on partial retries or new model additions.

## 4. Schema Versioning & Write-Once Rules

- Parquet writers validate every `Observation` batch against the PyArrow/Polars schema matching `schema_version` before writing to a temporary file and atomically renaming to `part-<uuid>.parquet`.
- Existing shard files MUST NEVER be overwritten or mutated in place; backfills append new shards under the new `run_id`.
- Additive nullable columns increment `schema_version` minor (`2.1.0`); removing, renaming, or changing types increments major (`3.0.0`). Readers reject unknown major versions loudly.

## 5. Verifiable Acceptance Criteria

1. **Cross-Consistency Invariant**: Parquet validator rejects any row with `status="ok"` and `output_json is None` (when `producer_kind != "embedding"`), or `status="error"` and `error_type is None`.
2. **Batch Round-Trip Attribution**: Given 1,000 shuffled batch responses with injected duplicate, missing, and swapped `custom_id` test cases, batch ingestion detects and rejects anomalies before creating any output Parquet file.
3. **Zero-Mutation Backfill**: Re-running after partial failure leaves prior `part-*.parquet` files byte-identical (checksum verified) and appends only the missing cells under a new `run_id` + `RunManifest`.
4. **Offline Cost Auditability**: Every non-null `estimated_cost_usd` in Parquet can be recomputed deterministically using only `input_tokens`/`output_tokens`/`cached_tokens` and `RunManifest.pricing_snapshot` without network access.
