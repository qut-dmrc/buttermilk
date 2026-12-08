# buttermilk

[![Tests](https://github.com/qut-dmrc/buttermilk/actions/workflows/tests.yml/badge.svg)](https://github.com/qut-dmrc/buttermilk/actions/workflows/tests.yml) [![License: GPL v3+](https://img.shields.io/badge/License-GPLv3+-blue.svg)](https://www.gnu.org/licenses/gpl-3.0) [![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/) [![PyPI version](https://img.shields.io/pypi/v/buttermilk.svg)](https://pypi.org/project/buttermilk/)

**Buttermilk observes; projects evaluate.**

Developed by and for [@QUT-DMRC](https://research.qut.edu.au/dmrc/) researchers, Buttermilk v2.0 is a stateless observation-capture library for humanities and social science (HASS) scholars, paired with in-repo `examples/study-starter/` workflows and reusable Copier snippets for institutional research-pipeline templates.

> **Branch & Migration Note**: Buttermilk is undergoing a zero-backwards-compatibility v2.0 architecture transition. The authoritative target architecture and decisions live in [`docs/specs/`](docs/specs/README.md) and [`docs/adr/`](docs/adr/README.md), with the full cutover plan in [`docs/plans/v2-release-plan.md`](docs/plans/v2-release-plan.md). Python code under `buttermilk/` currently holds outgoing 0.x modules pending v2.0 implementation.

## Core Thesis and Boundary

Computational HASS research demands strict separation between **reproducible stimulus/response observation** and **domain-specific evaluation**:

- **Buttermilk v2.0 owns observation capture**: stateless execution of LLM, embedding, and external predictor passes over immutable corpus records, emitting write-once schema-versioned `Observation` shards paired with an immutable `RunManifest`.
- **Study repositories own evaluation**: domain corpora, dbt/SQL transformations, validity filtering, inter-rater reliability (IRR), statistical models, and scholarly manuscripts live inside each project repository.

## v2.0 Stack and Capabilities

- **Model & Batch Execution**: `pydantic-ai-slim` (`pydantic_ai.direct` and `pydantic_ai.direct.model_request_batch` / `Model.batch_*` for OpenAI, Anthropic, and Gemini Developer APIs), plus thin official-SDK `BatchProducer` adapters for platforms PydanticAI batch excludes: Vertex AI multi-provider batch over `gs://` URIs (`[vertex]`/`[gcp]` via `google-genai`), Azure OpenAI batch (`[azure]` via `openai.AzureOpenAI`), and OpenRouter batch via OpenAI-compatible/optional HTTP adapter (`pydantic-ai-slim[openrouter]`).
- **Optional Embeddings, Chunking & COTS Predictors**: `[embed]` extra (`fastembed` ONNX embeddings + `chonkie` deterministic chunking), plus a minimal optional `ObservationProducer` protocol for COTS or non-LLM classifiers (`[evals]`/`[ml-heavy]`).
- **Config & Provenance**: `pydantic-settings`, runtime environment or OIDC Secret Manager injection (no disk-cached `models.json`), repo-local `models.yaml` aliases requiring explicit researcher parameters plus `hosting_provider` and `serving_region`, and `genai-prices` + `models-dev` metadata snapshotted into each `RunManifest`.
- **Immutable Data Connectors**: Equal first-class local Parquet + DuckDB/Polars storage (`hf://` or Git/DVC versioning) and institutional `[gcp]` BigQuery/GCS sinks (`[warehouse]` `dlt` loaders), with zero hardcoded project defaults.
- **Operational Observability**: `structlog` JSON logs and native `pydantic_ai` instrumentation (`Agent.instrument_all()` / `InstrumentationSettings`) emitting version-pinned OpenTelemetry GenAI operational spans (local JSONL default, optional `[telemetry]` Arize Phoenix or MLflow 3), strictly decoupled from primary `Observation` shards.
- **Stateless Execution & External Tools**: Single-run and shard-step CLI/Python entrypoints (local `uv`, Cloud Run Jobs + Cloud Workflows, Hugging Face Jobs `hf jobs uv run`, optional external Prefect 3 Push Work Pools) plus `[mcp]` (`pydantic-ai-slim[mcp]`, MCP `2026-07-28`) client integration for external servers such as `zotero-mcp`.

## Zero-Compatibility Cuts from 0.x

Buttermilk v2.0 drops legacy 0.x subsystems and compatibility layers:

- `litellm`, bespoke `ClientType` routing, built-in `toxicity/` classifiers, `imagegen`, and duplicated v1 YAML-mapping layers.
- Continuous daemons (`Consumer` queues, `SessionManager`, `slackbot`, `recoveryrunner`), `frontend/chat` (`automod`), and A2A `Orchestrator`/`HostAgent`/`GroupchatProcessor` pub/sub buses.
- Built-in Zotero coupling (`libs/zotero.py`, `rag_zotero`), `selenium`, and `gspread`.
- Hydra YAML `_target_` runtime composition, disk-cached `models.json`, hardcoded cloud project defaults, `QualScore`/`LLMScorer` evaluation leaks, and `weave` stubs.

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
