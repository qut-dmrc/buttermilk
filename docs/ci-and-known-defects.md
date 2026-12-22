# CI Workflows and Repository Ruleset Notes

Current CI and repository governance state for `qut-dmrc/buttermilk` (`v2/positioning-specs-plan`).

## Active CI Workflows

- **`Lint` (`.github/workflows/lint.yml`)**: Runs `ruff check`, `ruff format --check`, and `mypy buttermilk` on `pull_request` and pushes to `dev` and `v2/positioning-specs-plan`. All three checks—including `mypy`—are enforced and passing on `v2/positioning-specs-plan`.
- **`Test Suite` (`.github/workflows/tests.yml`)**: Runs offline unit tests, isolated `[s3]`/`[gcs]`/`[otel]`/`[google]` extras tests (`BM_REQUIRE_EXTRA`), and clean-wheel packaging + slow tests.
- **`Claude` / `Release` / `Release Artifacts`**: Optional workflow triggers in `.github/workflows/`.

## Repository Ruleset and Review Notes

- **`dev` branch merge-queue ruleset (`dev merge queue`)**: Requires status check `review-attestation` alongside `Lint`, even though the legacy `pr-pipeline.yml` review workflow is absent from `.github/workflows/`. Updating or clearing `review-attestation` requires repository admin permissions.
- **Copilot code review**: There are no repo-level Copilot review trigger workflows or rulesets configured in `qut-dmrc/buttermilk`; any Copilot review requests originate from individual GitHub user settings rather than repository automation.

## Legacy 0.x Subsystem Notes

Legacy 0.x issues around `AsyncDataUploader` multi-loop worker shutdown, `_emit_trace` BigQuery write swallowing in `processor_core.py`, and `QualScore` `$ref` schema errors apply only to the frozen `legacy/0.x` branch (`dev` `v0.0.x`), not to v2.0 (`v2/positioning-specs-plan`), which removed those subsystems in favor of `ObservableWrapper` and append-only `fsspec` JSONL sinks (`docs/specs/v2-architecture.md`).
