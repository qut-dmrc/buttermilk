# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate 2 unit tests for buttermilk.cli."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from buttermilk.cli import app

runner = CliRunner()


def test_cli_collect_dry_run_and_schema_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "cli-test-secret")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"record_id": "r1", "content": "Hello", "ground_truth": "gt"}\n', encoding="utf-8")
    cfg = tmp_path / "buttermilk.yaml"
    cfg.write_text(
        f"""corpus: {corpus}
sink: {tmp_path / "obs.jsonl.gz"}
reference_fields: [ground_truth]
prompts: ["Item: {{{{ content }}}}"]
params: {{ temperature: 0.0, max_tokens: 32 }}
endpoints:
  - {{ id: fast, kind: llm, model: openai/fast }}
""",
        encoding="utf-8",
    )

    res = runner.invoke(app, ["collect", "--config", str(cfg), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "dry_run=True" in res.output

    out_schema = tmp_path / "exported.schema.json"
    res_schema = runner.invoke(app, ["schema", "--output", str(out_schema)])
    assert res_schema.exit_code == 0, res_schema.output
    loaded = json.loads(out_schema.read_text(encoding="utf-8"))
    assert loaded["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_cli_collect_fails_loudly_on_missing_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"record_id": "r1", "content": "Hello"}\n', encoding="utf-8")
    cfg = tmp_path / "buttermilk.yaml"
    cfg.write_text(
        f"""corpus: {corpus}
sink: {tmp_path / "obs.jsonl.gz"}
params: {{ temperature: 0.0, max_tokens: 32 }}
endpoints:
  - {{ id: fast, kind: llm, model: openai/fast }}
""",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["collect", "--config", str(cfg), "--dry-run"])
    assert res.exit_code == 1
