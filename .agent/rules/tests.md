# Buttermilk Testing Conventions

## Core Philosophy: Boundary Mocks and Deterministic Fakes

Test real internal transformation, manifest, schema, and backfill logic directly. Never mock internal `buttermilk.*` modules or business logic.

- **Allowed mocks/fakes**:
  - `pydantic_ai.models.test.TestModel` and `FunctionModel` for deterministic LLM and agent response testing.
  - System-boundary fakes for HTTP/network transport, GCS/BigQuery clients (`[gcp]`), OIDC/Secret Manager lookups, subprocess/MCP transport (`[mcp]`), filesystem (`tmp_path`), clock/timestamps, and environment variables (`monkeypatch`).
- **Disallowed**:
  - Live API or live database calls in standard unit/PR test suites.
  - Legacy 0.x real-infrastructure fixtures (`real_bm`, `real_conf`) or Zotero test workarounds (`ZOTERO_LIBRARY_ID`).
  - Hardcoded concrete model names inside test helpers; use generic study alias placeholders (`coder_primary`, `embed_default`).

## Required v2.0 Test Coverage

- **Dry-run pre-flight**: Verify `--dry-run` resolves `models.yaml` aliases, validates explicit generation parameters, estimates cost bounds from `genai-prices` / `models-dev`, and exits `0` with zero outbound network calls.
- **Schema and manifest invariants**: Verify `Record` (`reference_excluded=True`, pre-construction gold-label stripping), `RunManifest` (`hosting_provider`, `serving_region`, zero secret material), and `Observation` cross-field constraints (`status="ok"` vs `status="error"`, `embedding` vs `output_json`).
- **Batch `custom_id` bijection and missing-item strictness**: Test that duplicates and unrecognized `custom_id` responses abort ingestion before writing shards, and missing responses emit `BatchMissingResponse` error rows and fail loudly unless `--allow-partial` is set.
- **Write-once Parquet and NULL-safe backfills**: Verify prior `part-*.parquet` files stay byte-identical across retries and `COALESCE(prompt_hash, '')` anti-joins handle `fastembed` (`prompt_hash=None`) and `cots` cells without Cartesian multiplication.
- **Prompt-caching static prefix order**: Verify system instructions, criteria/codebook, and output JSON schema serialize deterministically before per-record variable turns.

## Execution

Run tests with `uv run pytest` using `pytest-anyio` (never `pytest-asyncio`). See `docs/specs/` for verifiable acceptance criteria.
