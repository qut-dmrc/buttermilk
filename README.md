# buttermilk

[![Tests](https://github.com/qut-dmrc/buttermilk/actions/workflows/tests.yml/badge.svg)](https://github.com/qut-dmrc/buttermilk/actions/workflows/tests.yml) [![License: GPL v3+](https://img.shields.io/badge/License-GPLv3+-blue.svg)](https://www.gnu.org/licenses/gpl-3.0) [![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/) [![PyPI version](https://img.shields.io/pypi/v/buttermilk.svg)](https://pypi.org/project/buttermilk/)

**Buttermilk observes; projects evaluate.**

Developed by and for [@QUT-DMRC](https://research.qut.edu.au/dmrc/) researchers, Buttermilk v2.0 is a stateless observation-capture library and `uv`/Copier study template for humanities and social science (HASS) scholars.

> **Branch & Migration Note**: Buttermilk is undergoing a zero-backwards-compatibility v2.0 architecture transition. The authoritative target architecture and decisions live in [`docs/specs/`](docs/specs/README.md) and [`docs/adr/`](docs/adr/README.md). Python code under `buttermilk/` currently holds outgoing 0.x modules pending v2.0 implementation.

## Core Thesis and Boundary

Computational HASS research demands strict separation between **reproducible stimulus/response observation** and **domain-specific evaluation**:

- **Buttermilk v2.0 owns observation capture**: stateless execution of LLM, embedding, and external predictor passes over corpus records, emitting immutable write-once `Observation` Parquet shards paired with an immutable `RunManifest`.
- **Study repositories own evaluation**: domain corpora, dbt/SQL transformations, validity filtering, inter-rater reliability (IRR), statistical models, and scholarly manuscripts live inside each study repository initialized from the companion `uv` + Copier template.

## v2.0 Stack and Capabilities

- **Model & Batch Execution**: `pydantic-ai-slim` (`pydantic_ai.direct`, `BatchModelRequests`, `Embedder`, OpenRouter/OpenAI-compatible routing) for typed structured outputs across sync and batch sweeps.
- **Embeddings, Chunking & COTS Predictors**: `fastembed` (ONNX local embeddings) and `chonkie` for deterministic chunking, plus a minimal optional `ObservationProducer` protocol for COTS or non-LLM classifiers.
- **Config & Provenance**: `pydantic-settings`, runtime environment or OIDC Secret Manager injection (no disk-cached `models.json`), repo-local `models.yaml` aliases requiring explicit researcher parameters, and `genai-prices`/`models.dev` snapshotted into each `RunManifest`.
- **Immutable Data Connectors**: `dlt`, DuckDB, and Polars writing write-once Parquet shards (`hf://` or Git/DVC versioning; BigQuery/GCS as optional extras).
- **Operational Observability**: `structlog` JSON logs and version-pinned OpenTelemetry GenAI operational spans (local JSONL default, optional Arize Phoenix or MLflow 3), strictly decoupled from primary `Observation` shards.
- **Stateless Execution & External Tools**: Single-run and shard-step CLI/Python entrypoints (local `uv`, Cloud Run Jobs + Cloud Workflows, Hugging Face Jobs `hf jobs uv run`, optional Prefect 3 Push Work Pools) plus an MCP (`2026-07-28`) client boundary for external systems such as `zotero-mcp`.

## Zero-Compatibility Cuts from 0.x

Buttermilk v2.0 intentionally drops legacy 0.x subsystems without shims:

- `litellm`, bespoke multi-provider REST/SDK wrappers, built-in `toxicity/` classifiers, `imagegen`, and duplicated `batch/` vendor managers.
- Continuous daemons (`Consumer` queues, `SessionManager`, `slackbot`, `recoveryrunner`), `frontend/chat` (`automod`), and A2A `Orchestrator`/`HostAgent`/`GroupchatProcessor` pub/sub buses.
- Built-in Zotero coupling (`libs/zotero.py`, `rag_zotero`), `selenium`, and `gspread`.
- Hydra YAML `_target_` runtime composition, disk-cached `models.json`, hardcoded cloud project defaults, `QualScore`/`LLMScorer` evaluation leaks, and `weave` stubs.

## Documentation

- **[`docs/README.md`](docs/README.md)** — Documentation hub.
- **[`docs/specs/`](docs/specs/README.md)** — v2.0 architecture, observation/manifest schemas, and connector/template specifications.
- **[`docs/adr/`](docs/adr/README.md)** — MADR architectural decision records (`0001`–`0006`).
- **[`CONTRIBUTING.md`](CONTRIBUTING.md)** — Development setup (`uv`), testing markers, and licensing rules.

## Development Setup

```bash
git clone https://github.com/qut-dmrc/buttermilk.git
cd buttermilk
uv sync --extra dev
uv run pytest -m "not slow and not endtoend and not demo"
```

## Contributing, Citation, and License

- Follow [**CONTRIBUTING.md**](CONTRIBUTING.md), [**CODE_OF_CONDUCT.md**](CODE_OF_CONDUCT.md), and [**SECURITY.md**](SECURITY.md).
- Academic citation metadata lives in [`CITATION.cff`](CITATION.cff).
- Released under **GPL-3.0-or-later** — see [`LICENSE`](LICENSE).
