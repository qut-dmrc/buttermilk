# Observation and Run Manifest Schema Specification

- **Status**: Target Specification (v2.0)
- **Schema Version**: `2.0.0`

## Design Goals

Every observation emitted by Buttermilk v2.0 must be self-describing, write-once, verifiable against its input record(s) and static prompt bytes, attributable to its exact `hosting_provider` and `serving_region`, and queryable across heterogeneous producers (LLMs, embeddings, and external COTS predictors) without consulting operational trace logs.

## Canonical Entities

### `Record` (Input Corpus Unit)

Records represent immutable corpus items supplied by a study repository. Corpus loaders MUST strip any downstream reference/gold labels BEFORE constructing `Record` instances.

| Field                | Type                       | Required | Constraints / Notes                                                                                              |
| -------------------- | -------------------------- | -------- | ---------------------------------------------------------------------------------------------------------------- |
| `record_id`          | `str`                      | Yes      | Stable study-assigned identifier; non-empty                                                                      |
| `record_hash`        | `str`                      | Yes      | SHA-256 hex digest of canonical serialized whole record                                                          |
| `record_hashes`      | `list[RecordHashEntry]`    | Yes      | Non-empty tuple list (`{part_id, content_type, sha256}`) covering text/media/chunk parts for tamper verification |
| `content`            | `str \| list[ContentPart]` | Yes      | Normalized text and/or typed multimodal parts (`text`, `image_ref`, `chunk_offset`)                              |
| `source_uri`         | `str \| None`              | No       | Originating corpus URI (e.g., local path, `hf://`, DVC pointer, `gs://`)                                         |
| `metadata`           | `dict[str, Any]`           | Yes      | Non-label corpus metadata (date, jurisdiction, speaker, chunk index)                                             |
| `reference_excluded` | `bool`                     | Yes      | Always `true`; loader validation fails loudly if configured gold-label columns remain present pre-construction   |

### `RunManifest` (Immutable Execution Header)

Written once to the durable study sink (`manifests/manifest_<manifest_id>.json`, local or GCS/BigQuery when `[gcp]` is configured) before executing `--smoke` or full cells.

| Field                | Type                            | Required | Constraints / Notes                                                                                                                                                             |
| -------------------- | ------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`     | `str`                           | Yes      | SemVer (`"2.0.0"`)                                                                                                                                                              |
| `manifest_id`        | `str`                           | Yes      | Deterministic UUIDv7 or content-addressed ID                                                                                                                                    |
| `run_id`             | `str`                           | Yes      | Unique execution identifier linking all emitted observations and durable batch index                                                                                            |
| `created_at`         | `datetime`                      | Yes      | UTC ISO-8601 timestamp                                                                                                                                                          |
| `buttermilk_version` | `str`                           | Yes      | Installed `buttermilk` package version                                                                                                                                          |
| `study_git_sha`      | `str`                           | Yes      | Study repository HEAD commit (plus `-dirty` rejection or explicit dirty flag)                                                                                                   |
| `uv_lock_hash`       | `str`                           | Yes      | SHA-256 of study `uv.lock`                                                                                                                                                      |
| `model_aliases`      | `dict[str, ResolvedModelSpec]`  | Yes      | Map of `model_alias` to `{provider_model_id, hosting_provider, serving_region, endpoint_base, explicit_generation_params, config_hash}`                                         |
| `prompt_templates`   | `dict[str, PromptSnapshot]`     | Yes      | Template ID, SHA-256 of static system/codebook prefix + user template, output Pydantic schema JSON hash                                                                         |
| `pricing_snapshot`   | `dict[str, ModelPriceSnapshot]` | Yes      | Sourced at run start from `genai-prices` and `models-dev` (`input_per_1m`, `output_per_1m`, `cached_read_per_1m`, `snapshot_source`, `captured_at`)                             |
| `execution_env`      | `ExecutionEnvMetadata`          | Yes      | Runner type (`local`, `cloud_run_job`, `hf_job`, `prefect_push`), operational `concurrency`/`backoff` policy, Python version, OS, `--dry-run`/`--smoke`/`--allow-partial` flags |

**No Disk Secret Leakage**: `RunManifest` records `hosting_provider`, `serving_region`, model IDs, and endpoint URLs ONLY, never API keys, bearer tokens, or Secret Manager payloads.

### `Observation` (Append-Only Research Row)

Persisted as write-once Parquet shards (`observations/run_id=<run_id>/part-<shard>.parquet`) and/or BigQuery rows under `[gcp]`. Supports both single-record and paired/multi-record observations cleanly via `record_hash` and `record_hashes[]`.

| Field                | Type                                  | Required    | Constraints / Notes                                                                                                                                                                         |
| -------------------- | ------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`     | `str`                                 | Yes         | SemVer (`"2.0.0"`)                                                                                                                                                                          |
| `observation_id`     | `str`                                 | Yes         | Unique per emitted row                                                                                                                                                                      |
| `run_id`             | `str`                                 | Yes         | Foreign key to `RunManifest.run_id`                                                                                                                                                         |
| `manifest_id`        | `str`                                 | Yes         | Foreign key to `RunManifest.manifest_id`                                                                                                                                                    |
| `custom_id`          | `str`                                 | Yes         | Deterministic cell key (see [Deterministic `custom_id` and Backfill Anti-Join Key](#deterministic-custom_id-and-backfill-anti-join-key))                                                    |
| `record_id`          | `str`                                 | Yes         | Primary or deterministic composite identifier (`record_a` or sorted paired ID key)                                                                                                          |
| `record_hash`        | `str`                                 | Yes         | SHA-256 of canonical single record, or SHA-256 of sorted `(record_id, record_hash)` pairs for paired/multi-record observations                                                              |
| `record_hashes`      | `list[ObservationRecordRef]`          | Yes         | Ordered/role-tagged list (`{record_id, record_hash, role}`); length `1` for single-record and `>= 2` for paired/multi-record comparisons                                                    |
| `producer_id`        | `str`                                 | Yes         | Producer identifier (e.g., `pydantic_ai`, `vertex_batch`, `azure_batch`, `fastembed`, `cots:<name>`)                                                                                        |
| `producer_kind`      | `Literal["llm", "cots", "embedding"]` | Yes         | Discriminator for downstream dbt staging                                                                                                                                                    |
| `model_alias`        | `str`                                 | Yes         | Study-configured alias from `models.yaml` (required for LLM, `fastembed`, and `cots` predictors alike)                                                                                      |
| `provider_model_id`  | `str`                                 | Yes         | Concrete model/endpoint identifier (`provider_model_id`, ONNX model ID for `fastembed`, or COTS API version)                                                                                |
| `hosting_provider`   | `str`                                 | Yes         | Hosting provider executing the call (`openai`, `anthropic`, `google`, `vertex_ai`, `azure`, `openrouter`, `local`, or COTS vendor)                                                          |
| `serving_region`     | `str \| None`                         | No          | Cloud serving location (`us-central1`, `global`, `eastus`) or `None` when local/unregionalized                                                                                              |
| `prompt_hash`        | `str \| None`                         | Conditional | SHA-256 of static + template prompt + schema for `"llm"`; `None` for `"fastembed"` embeddings (config hashed in `RunManifest`); `None` for `"cots"` unless text criteria/rubric is supplied |
| `repeat_idx`         | `int`                                 | Yes         | Non-negative repetition index (`>= 0`)                                                                                                                                                      |
| `attempt`            | `int`                                 | Yes         | Attempt counter (`>= 1`)                                                                                                                                                                    |
| `status`             | `Literal["ok", "error"]`              | Yes         | Strict binary completion state                                                                                                                                                              |
| `output_json`        | `str \| None`                         | Conditional | Canonical JSON string of Pydantic structured output when `status == "ok"` and `producer_kind in ("llm", "cots")`, else `None`                                                               |
| `embedding`          | `list[float] \| None`                 | Conditional | Vector payload when `status == "ok"` and `producer_kind == "embedding"`, else `None`                                                                                                        |
| `error_type`         | `str \| None`                         | Conditional | Exception class when `status == "error"`, else `None`                                                                                                                                       |
| `error_message`      | `str \| None`                         | Conditional | Diagnostic failure detail when `status == "error"`, else `None`                                                                                                                             |
| `raw_response_ref`   | `str \| None`                         | No          | Optional pointer to unparsed provider response when parsing fails                                                                                                                           |
| `input_tokens`       | `int \| None`                         | No          | Prompt tokens reported by provider                                                                                                                                                          |
| `output_tokens`      | `int \| None`                         | No          | Completion tokens reported by provider                                                                                                                                                      |
| `cached_tokens`      | `int \| None`                         | No          | Cache-read tokens reported by provider                                                                                                                                                      |
| `estimated_cost_usd` | `float \| None`                       | No          | Computed strictly from `RunManifest.pricing_snapshot`                                                                                                                                       |
| `latency_ms`         | `int`                                 | Yes         | Wall-clock call duration (`>= 0`)                                                                                                                                                           |
| `observed_at`        | `datetime`                            | Yes         | UTC ISO-8601 timestamp                                                                                                                                                                      |

### Non-LLM `model_alias` and `prompt_hash` Provenance Rules

- **`fastembed` (`producer_kind="embedding"`)**: Study `models.yaml` declares the embedding alias (e.g., `embed_primary`) with `hosting_provider="local"`, exact ONNX model ID, and chunking config (`chonkie` chunk size/overlap) recorded in `RunManifest.model_aliases[model_alias].config_hash`. `Observation.prompt_hash` MUST be `None`.
- **`cots` (`producer_kind="cots"`)**: Study `models.yaml` declares the COTS predictor alias, `provider_model_id`, `hosting_provider`, `serving_region`, and thresholds in `config_hash`. `Observation.prompt_hash` is `None` unless the external API accepts rubric/criteria prompt text, in which case `prompt_hash` hashes that text.

## Deterministic `custom_id` and Backfill Anti-Join Key

Batch providers enforce length limits on `custom_id` (commonly 64 characters) while requiring unique per-request attribution across mixed sweeps.

1. **Backfill Identity Tuple**: Every logical observation cell is uniquely identified by: `(record_id, record_hash, producer_id, COALESCE(prompt_hash, ''), model_alias, repeat_idx)` Using `COALESCE(prompt_hash, '')` (or SQL `IS NOT DISTINCT FROM`) guarantees NULL-safe anti-joins when `prompt_hash` is `None` for `fastembed` or `cots` producers.
2. **`custom_id` Derivation and Durable Index**: Compute `sha256` over the canonical UTF-8 pipe-joined tuple prefixed with `run_id`, encoded as `bm2_<run_prefix>_<24_hex_digest>` (always `<= 64` ASCII chars), and persist the full mapping (`custom_id -> identity tuple`) to the **durable study sink** (`manifests/batch_index_<run_id>.json`, local or GCS/BigQuery under `[gcp]`) BEFORE submitting batch jobs. Never rely solely on ephemeral container local disk.
3. **Bijection and Missing-Item Enforcement**: When collecting provider batch results:
   - Every response `custom_id` MUST exist in the durable batch index; unrecognized IDs abort ingestion before writing shards.
   - Duplicate `custom_id` responses abort ingestion before writing shards.
   - Missing `custom_id` entries from submitted batches MUST emit explicit `status="error"` observations (`error_type="BatchMissingResponse"`) AND fail the batch command with a non-zero exit code (`BatchIncompleteError`), UNLESS the researcher explicitly passes `--allow-partial` to commit partial results and resolve remaining cells via backfill.

## Schema Versioning and Write-Once Rules

- Parquet/BigQuery writers validate every `Observation` batch against the schema matching `schema_version` before atomic shard creation (temp file then atomic rename to `part-<uuid>.parquet`).
- Existing shard files MUST NEVER be overwritten or mutated in place; backfills append new shards under the new `run_id`.
- Additive nullable columns increment `schema_version` minor (`2.1.0`); removing, renaming, or changing types increments major (`3.0.0`). Readers reject unknown major versions loudly.

## Verifiable Acceptance Criteria

1. **Cross-Consistency Invariant**: Schema validator rejects any row with `status="ok"` when (`producer_kind in ("llm", "cots") and output_json is None`) or (`producer_kind == "embedding" and embedding is None`), or when `status="error"` and `error_type is None`.
2. **Paired & Single Provenance Parity**: Paired comparison `Observation` rows carry distinct entries in `record_hashes[]` (length `>= 2`) matching input records while retaining deterministic composite `record_id` and `record_hash`.
3. **Batch Round-Trip Attribution**: Given 1,000 shuffled batch responses with injected duplicate, unknown, and missing `custom_id` cases, ingestion rejects duplicates/unknowns with zero partial shards and exits non-zero on missing items unless `--allow-partial` is passed (after persisting `BatchMissingResponse` rows).
4. **NULL-Safe Zero-Mutation Backfill**: Re-running `fastembed` (`prompt_hash=None`) or LLM sweeps after partial failure leaves prior `part-*.parquet` files byte-identical (checksum verified) and executes only missing/errored identity tuples.
5. **Offline Cost Auditability**: Every non-null `estimated_cost_usd` in storage can be recomputed deterministically using only reported token counts and `RunManifest.pricing_snapshot` without network access.
