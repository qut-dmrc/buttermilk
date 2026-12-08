# buttermilk

[![Tests](https://github.com/qut-dmrc/buttermilk/actions/workflows/tests.yml/badge.svg)](https://github.com/qut-dmrc/buttermilk/actions/workflows/tests.yml) [![License: GPL v3+](https://img.shields.io/badge/License-GPLv3+-blue.svg)](https://www.gnu.org/licenses/gpl-3.0) [![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/) [![PyPI version](https://img.shields.io/pypi/v/buttermilk.svg)](https://pypi.org/project/buttermilk/)

**Buttermilk observes; projects evaluate.**

Developed by and for [@QUT-DMRC](https://research.qut.edu.au/dmrc/) researchers, Buttermilk v2.0 is a stateless observation-capture library for humanities and social science (HASS) scholars, paired with a plain self-contained `examples/study-starter/` directory.

> **Branch & Migration Note**: Buttermilk is undergoing a zero-backwards-compatibility v2.0 architecture transition. The authoritative target architecture and decisions live in [`docs/specs/`](docs/specs/README.md) and [`docs/adr/`](docs/adr/README.md), with the full cutover plan in [`docs/plans/v2-release-plan.md`](docs/plans/v2-release-plan.md). Python code under `buttermilk/` currently holds outgoing 0.x modules pending v2.0 implementation.

## Core Thesis and Boundary

Computational HASS research demands strict separation between **reproducible stimulus/response observation** and **domain-specific evaluation**:

- **Buttermilk v2.0 owns observation capture**: stateless async/streaming execution of LLM/omnimodal, external COTS moderation, and REST/GraphQL API passes over immutable corpus records, emitting append-only `.jsonl` / `.jsonl.gz` `Observation` envelopes (persisting untouched wire `raw_response` JSON) paired with an immutable `RunManifest`.
- **Study repositories own evaluation**: domain corpora, dbt/SQL transformations, validity filtering, inter-rater reliability (IRR), statistical models, and scholarly manuscripts live inside each project repository.

## v2.0 Stack and Capabilities

- **Unified Observable API Wrapper**: One generic `httpx` Observable API Wrapper (`ObservableWrapper`) across LLM/omnimodal endpoints, external COTS moderation APIs, and REST/GraphQL data sources, persisting `record_hashes[]` (SHA-256 after stripping configured `reference_fields`), request/template provenance hashes, untouched wire `raw_response` JSON, and explicit `status="error"` records. Optional structured JSON-schema validation and LLM usage/cost surfacing never strip or mutate `raw_response`.
- **OpenRouter-Default LLM Adapter**: One thin OpenAI-compatible `httpx` adapter (`OpenAIAdapter`) defaulting `base_url` to OpenRouter (`https://openrouter.ai/api/v1`, overridable for direct OpenAI-compatible APIs or local `vLLM`/`Ollama`), supporting OpenRouter `provider`/`zdr` routing and deterministic single leading system-block prefix caching with Anthropic `cache_control` breakpoints. Batch APIs are deferred out of v2.0 (live async/streaming + 90% prefix caching first).
- **Config & Provenance**: Python-first `buttermilk.collect(...)` entrypoint paired with one flat `$schema`-validated `buttermilk.yaml` (`extra="forbid"`, `${ENV_VAR}` interpolation, ephemeral env/OIDC secrets, zero disk secret caches) and an immutable `RunManifest`.
- **Universal `fsspec` JSONL Storage & Optional `[dlt]`**: Core writes append-only `.jsonl` / `.jsonl.gz` envelopes via `fsspec` (`file://`, `s3://` + `endpoint_url` for S3/Cloudflare R2/B2/MinIO via `[s3]`, `gs://` via `[gcs]`, `az://`, `hf://`). Optional `[dlt]` (`raw_response` typed as `data_type="json"`) supports SQL warehouses and declarative `rest_api` pagination.
- **Vendor-Neutral Observability**: Core depends only on `opentelemetry-api` + `structlog` JSON logging, exporting standard OTLP spans to any collector via optional `[otel]` and `OTEL_EXPORTER_OTLP_ENDPOINT`.
- **Stateless Execution & External Tools**: Live async/streaming execution via `buttermilk.collect(...)` and CLI entrypoints (local `uv`, Cloud Run Jobs + Cloud Workflows, `hf jobs uv run`, external Prefect 3 Push Work Pools), plus optional `[mcp]` for out-of-process MCP (`2026-07-28`) servers such as `zotero-mcp`.

## Zero-Compatibility Cuts and Deferrals from 0.x

Buttermilk v2.0 drops legacy 0.x subsystems and excludes heavy or redundant stacks:

- `litellm`, `pydantic-ai-slim`, `genai-prices`, `models-dev`, bespoke `ClientType` routing, vendor SDK matrices, and `BatchProducer` / Batch APIs (deferred out of v2.0).
- Core `duckdb`, `polars`, `pyarrow`, `DVC`, hardcoded Parquet, and heavy extras (`[ml-heavy]`, `[evals]`, `[vertex]`, `[azure]`, `[duckdb]`, `[polars]`).
- Built-in `toxicity/` classifiers, `imagegen`, `libs/zotero.py` (`pyzotero`), `selenium`, `gspread`, and `themoviedb`.
- Continuous daemons (`Consumer` queues, `SessionManager`, `slackbot`, `recoveryrunner`), `frontend/chat` (`automod`), and A2A `Orchestrator`/`HostAgent`/`GroupchatProcessor` pub/sub buses.
- Hydra YAML `_target_` runtime composition, multi-file `study.yaml` + `models.yaml`, disk-cached `models.json`, hardcoded cloud project defaults, `QualScore`/`LLMScorer` evaluation leaks, `traceloop-sdk`, and `weave` stubs.

## Documentation

- [`docs/README.md`](docs/README.md): Documentation hub.
- [`docs/specs/`](docs/specs/README.md): v2.0 architecture, observation/manifest schemas, and connector/starter specifications.
- [`docs/adr/`](docs/adr/README.md): MADR architectural decision records (`0001` through `0006`).
- [`docs/plans/v2-release-plan.md`](docs/plans/v2-release-plan.md): Zero-backwards-compatibility v2.0 release plan, cut matrix, probes, and phases.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): Development setup (`uv`), testing markers, and licensing rules.

## Development Setup

```bash
git clone https://github.com/qut-dmrc/buttermilk.git
cd buttermilk
# Outgoing 0.x `dev` branch:
uv sync --extra dev
# v2.0 (PEP 735 dependency groups): uv sync --locked --group dev
uv run pytest -m "not slow and not endtoend and not demo"
```

## Contributing, Citation, and License

- Follow [**CONTRIBUTING.md**](CONTRIBUTING.md), [**CODE_OF_CONDUCT.md**](CODE_OF_CONDUCT.md), and [**SECURITY.md**](SECURITY.md).
- Academic citation metadata lives in [`CITATION.cff`](CITATION.cff).
- Released under **GPL-3.0-or-later**; see [`LICENSE`](LICENSE).
