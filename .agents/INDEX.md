# Documentation Index

Verified file map for agents working in the `buttermilk` repository. Read authoritative v2.0 specs and ADRs before proposing or planning architectural work; treat `.py` modules under `buttermilk/` as outgoing 0.x code unless noted otherwise.

## Agent Doctrine

- `.agent/CORE.md` — Core repository invariants (path discovery, fail-loud errors, researcher-explicit parameters, testing boundaries).
- `.agent/rules/config.md` — v2.0 configuration, secret injection, YAML model aliases, and `RunManifest` rules.
- `.agent/rules/techstack.md` — v2.0 dependency stack and zero-compatibility cuts from 0.x.
- `.agent/rules/STYLE.md` — Coding, logging, schema, and formatting conventions.
- `.agent/rules/tests.md` — Test boundary and fixture standards.
- `.agent/workflows/` — Legacy 0.x debugging, performance, and workflow guides (`DEBUGGING.md`, `DEVELOPMENT.md`, `GROUPCHAT-DEBUG.md`, `PERFORMANCE_TESTING.md`, `TESTING.md`).
- `CLAUDE.md`, `AGENTS.md`, `GEMINI.md` — Root entry points importing `.agent/CORE.md`.

## Positioning, Specs, and ADRs

- `README.md` — v2.0 positioning ("Buttermilk observes; projects evaluate") and scope cuts.
- `docs/README.md` — Documentation index.
- `docs/specs/README.md` — Technical specs: `v2-architecture.md`, `observation-and-manifest-schema.md`, `connectors-and-study-template.md`.
- `docs/adr/README.md` — MADRs `0001` through `0006`.
- `docs/plans/v2-release-plan.md` — Full zero-backwards-compatibility v2.0 cut matrix, validation probes, and phased release plan.
- `CONTRIBUTING.md` — `uv` setup, markers, GPL-3.0-or-later SPDX rule, release workflow.
- `pyproject.toml` — Dependencies, pytest markers, `ruff`, `mypy`, and entry-point config.

## Current 0.x Package & Test Layout

- `buttermilk/_core/` — Current 0.x core internals (`config_bootstrap`, `execution_context`, `llms`, `agent`, `orchestrator`, `contract`, `log`).
- `buttermilk/agents/`, `buttermilk/orchestrators/`, `buttermilk/runner/`, `buttermilk/api/` — Current 0.x agent, A2A groupchat, runner, and FastAPI modules.
- `buttermilk/batch/`, `buttermilk/toxicity/`, `buttermilk/libs/`, `buttermilk/frontend/` — Current 0.x batch, toxicity, Zotero/Slack/HF, and chat frontend modules.
- `buttermilk/storage/`, `buttermilk/processors/`, `buttermilk/data/`, `buttermilk/utils/`, `buttermilk/schemas/` — Storage, processors, data loaders, OTel/BigQuery utilities, JSON/SQL schemas.
- `buttermilk/conf/` — Current 0.x Hydra configuration directory.
- `tests/` — Unit, integration, performance, and end-to-end tests (`tests/conftest.py`, `tests/CLAUDE.md`).
