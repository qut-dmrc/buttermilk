# Buttermilk Testing Conventions

## Core Philosophy: Boundary Mocks and Deterministic Fakes

Test real internal wrapper, config, hashing, manifest, and JSONL sink logic directly. Never mock internal `buttermilk.*` modules or business logic.

- **Allowed mocks/fakes**:
  - `httpx.MockTransport` for deterministic HTTP, OpenRouter/OpenAI-compatible LLM, COTS API, and REST/GraphQL response testing.
  - System-boundary fakes for `fsspec` filesystems (`tmp_path` or in-memory FS), OIDC/environment lookups (`monkeypatch`), subprocess/MCP transport (`[mcp]`), OTLP exporters (`[otel]`), and clock/timestamps.
- **Disallowed**:
  - Live API or live database calls in standard unit/PR test suites.
  - `pydantic_ai` `TestModel`/`FunctionModel`, legacy 0.x real-infrastructure fixtures (`real_bm`, `real_conf`), or Zotero test workarounds (`ZOTERO_LIBRARY_ID`).
  - Hardcoded concrete model names inside test helpers; use generic alias placeholders (`flagship`, `mid-tier`, `fast`, `model_alias`).

## Required v2.0 Test Coverage

- **Dry-run pre-flight**: Verify `--dry-run` validates `buttermilk.yaml` (`extra="forbid"`), resolves `${ENV_VAR}` placeholders and `buttermilk.collect(...)` settings, strips `reference_fields`, and exits `0` with zero outbound network calls.
- **`reference_fields` stripping and `record_hashes[]`**: Verify configured `reference_fields` are stripped prior to call execution and `record_hashes[]` plus request/template provenance hashes are recorded accurately on each observation.
- **Verbatim `raw_response` JSONL persistence**: Verify append-only `.jsonl` / `.jsonl.gz` envelopes persist the untouched wire JSON `raw_response` (never stripped or mutated by optional JSON-schema validation or usage/cost surfacing) alongside an immutable `RunManifest` containing zero secret material.
- **Prefix-clean `cache_control` ordering**: Verify the single leading system block (instructions, criteria/codebook, output schema) with Anthropic `cache_control` breakpoints serializes deterministically before per-record variable turns.
- **Loud error accounting**: Verify invalid config, missing secrets, schema mismatches, and sink failures raise immediately, while per-item HTTP/API errors are recorded explicitly as `status="error"` observations with diagnostic `error_type` and `error_message` (never coerced to empty/success outputs).

## Execution

Run tests with `uv run pytest` using `pytest-anyio` (never `pytest-asyncio`).
