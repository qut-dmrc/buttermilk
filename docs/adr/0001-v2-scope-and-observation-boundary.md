# Define v2.0 Scope Around Stateless Observation Capture

## Context and Problem Statement

Buttermilk v1 bundled LLM wrappers, toxicity classifiers, evaluation scoring, a real-time chat UI, queue daemons, and domain bibliography tooling in one package. That coupling leaked study-specific evaluation schemas into core infrastructure and risked mutating evaluation criteria upstream of published studies. How should Buttermilk v2.0 bound the shared library relative to individual research repositories?

## Considered Options

- Retain the v1 monolith (orchestrated flows, evaluators, web UI, and external service wrappers inside core).
- Scope Buttermilk v2.0 strictly to stateless observation capture ("Buttermilk observes; projects evaluate") via one generic `httpx` Observable API Wrapper, distributed from git, leaving domain corpora, dbt/SQL models, validity filtering, IRR/statistics, and reporting to project repositories.
- Reduce Buttermilk to a prompt-rendering helper without a standard observation envelope or run manifest.

## Decision Outcome

Chosen option: "Scope Buttermilk v2.0 strictly to stateless observation capture ("Buttermilk observes; projects evaluate") via one generic `httpx` Observable API Wrapper, distributed from git, leaving domain corpora, dbt/SQL models, validity filtering, IRR/statistics, and reporting to project repositories", with zero backwards compatibility for v1 UI, evaluation, or orchestration layers, because separating reproducible stimulus/response capture from study-owned analytical evaluation prevents upstream logic leaks while keeping core dependencies minimal.

### Consequences

- Good, because study repositories own ground-truth alignment, validity checks, dbt transformations, and statistical models without pushing domain assumptions into core.
- Good, because cutting `frontend/chat`, `agents/evaluators/scorer.py`, `toxicity/`, and A2A runtime shrinks maintenance surface and enforces schema-versioned `Observation` envelopes and `RunManifest` artifacts.
- Good, because the repository ships no study scaffolding to maintain: dbt and study scaffolding live in the separate academicOps research-pipeline template, and worked demos come from real research projects.
- Bad, because existing v1 flows cannot upgrade in place; studies adopt v2.0 with a fresh `buttermilk.yaml`.
- Bad, because Buttermilk no longer provides turnkey evaluation dashboards or built-in IRR scripts out of the box.

## History

- Superseded v1 position: v1 combined agent workflows, `QualScore`/`LLMScorer` evaluators, off-the-shelf toxicity classifiers, and the `automod` web frontend inside the core Python package.
- Superseded early v2 draft: proposed reusable cross-repo Copier fragments alongside `examples/study-starter/`.
- Superseded v2 position: paired the library with a plain self-contained `examples/study-starter/` directory in this repository. Dropped because dbt and study scaffolding belong in the separate academicOps research-pipeline template and worked demos should come from real research projects.
- Current position: Buttermilk is distributed from git, not PyPI (`buttermilk = { git = "https://github.com/qut-dmrc/buttermilk.git", tag = "v2.0.0" }`).
