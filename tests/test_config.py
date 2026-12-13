# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate 1 unit tests for buttermilk.config and Draft 2020-12 JSON schema."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
import yaml
from pydantic import ValidationError

from buttermilk.config import (
    CollectConfig,
    CorpusConfig,
    MCPServerConfig,
    export_config_schema,
    is_openrouter_url,
    load_config,
    load_records,
    resolve_endpoint_api_key,
    resolve_env_placeholders,
)


def test_archetype_configs_validate_against_pydantic_and_exported_schema(tmp_path: Path, isolated_home: Path) -> None:
    schema_path = tmp_path / "buttermilk.schema.json"
    schema = export_config_schema(schema_path)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["additionalProperties"] is False
    for def_name, def_schema in schema.get("$defs", {}).items():
        if def_schema.get("type") == "object":
            assert def_schema.get("additionalProperties") is False, f"{def_name} missing additionalProperties: false"

    blind_judging_yaml = tmp_path / "blind.yaml"
    blind_judging_yaml.write_text(
        """# yaml-language-server: $schema=./buttermilk.schema.json
corpus: corpora/items.jsonl
sink: observations/blind_judging.jsonl.gz
reference_fields: [ground_truth]
system_prompt: prompts/judge_system.md
prompts: [prompts/judge_turn.j2]
output_schema: prompts/judgment.schema.json
criteria: [clarity, accuracy, fairness, harm]
repeats: 5
concurrency: 12
backoff: { initial_delay_s: 1.0, max_delay_s: 30.0, max_attempts: 4 }
params: { temperature: 0.2, max_tokens: 1024 }
provider: { zdr: true, data_collection: deny }
endpoints:
  - { id: flagship, kind: llm, model: anthropic/claude-sonnet-4 }
  - { id: mid-tier, kind: llm, model: openai/gpt-4o }
  - { id: fast, kind: llm, model: google/gemini-2.5-flash }
""",
        encoding="utf-8",
    )
    cfg = load_config(blind_judging_yaml)
    assert len(cfg.endpoints) == 3
    assert cfg.provider is not None
    assert cfg.provider.zdr is True

    raw_doc = yaml.safe_load(blind_judging_yaml.read_text(encoding="utf-8"))
    jsonschema.validate(instance=raw_doc, schema=json.loads(schema_path.read_text(encoding="utf-8")))
    assert not (isolated_home / ".cache" / "buttermilk").exists()


def test_config_rejects_unknown_keys_missing_params_duplicate_ids_and_non_openrouter_provider(tmp_path: Path) -> None:
    base = {
        "corpus": "items.jsonl",
        "sink": "out.jsonl.gz",
        "params": {"temperature": 0.0, "max_tokens": 128},
        "endpoints": [{"id": "ep1", "model": "openai/gpt-4o"}],
    }
    schema = export_config_schema()

    # Unknown key rejected by both Pydantic and JSON Schema
    with pytest.raises(ValidationError):
        CollectConfig(**base, unexpected_key=True)  # type: ignore[call-arg]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance={**base, "unexpected_key": True}, schema=schema)

    # Missing GenerationParams fails loudly
    with pytest.raises(ValidationError, match="params"):
        CollectConfig(corpus="c.jsonl", sink="s.jsonl.gz", endpoints=[{"id": "ep1", "model": "x"}])

    # Duplicate endpoint IDs fail loudly
    with pytest.raises(ValidationError, match="Duplicate"):
        CollectConfig(
            corpus="c.jsonl",
            sink="s.jsonl.gz",
            params={"temperature": 0.1, "max_tokens": 64},
            endpoints=[{"id": "dup", "model": "a"}, {"id": "dup", "model": "b"}],
        )

    # Explicit LLMEndpoint.provider on non-OpenRouter base_url fails loudly
    with pytest.raises(ValidationError, match="provider"):
        CollectConfig(
            corpus="c.jsonl",
            sink="s.jsonl.gz",
            params={"temperature": 0.1, "max_tokens": 64},
            endpoints=[
                {
                    "id": "local",
                    "model": "llama3",
                    "base_url": "http://localhost:11434/v1",
                    "provider": {"zdr": True},
                }
            ],
        )

    assert is_openrouter_url("https://openrouter.ai/api/v1") is True
    assert is_openrouter_url("http://localhost:11434/v1") is False


def test_env_interpolation_strict_and_rejects_defaults_or_expressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OBS_BUCKET", "study-bucket")
    monkeypatch.delenv("MISSING_SECRET", raising=False)

    assert resolve_env_placeholders("s3://${OBS_BUCKET}/runs/") == "s3://study-bucket/runs/"

    with pytest.raises(ValueError, match="MISSING_SECRET"):
        resolve_env_placeholders("Bearer ${MISSING_SECRET}")

    for bad in ["${VAR:-fallback}", "${{ matrix.model }}", "${bad_lower}", "${}"]:
        with pytest.raises(ValueError, match=r"Unsupported|Invalid"):
            resolve_env_placeholders(bad)

    yaml_bad = tmp_path / "bad_env.yaml"
    yaml_bad.write_text(
        """corpus: c.jsonl
sink: s3://${MISSING_SECRET}/out/
params: { temperature: 0.2, max_tokens: 64 }
endpoints:
  - { id: e1, model: openai/gpt-4o }
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="MISSING_SECRET"):
        load_config(yaml_bad)


def test_resolve_endpoint_api_key_openrouter_vs_local(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = CollectConfig(
        corpus="c.jsonl",
        sink="s.jsonl.gz",
        params={"temperature": 0.1, "max_tokens": 32},
        endpoints=[
            {"id": "or_ep", "model": "openai/gpt-4o"},
            {"id": "local_ep", "model": "llama3", "base_url": "http://localhost:11434/v1"},
        ],
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        resolve_endpoint_api_key(cfg.endpoints[0])

    assert resolve_endpoint_api_key(cfg.endpoints[1]) is None

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-ephemeral-token")
    assert resolve_endpoint_api_key(cfg.endpoints[0]) == "or-ephemeral-token"


def test_mcp_server_config_transport_mutual_exclusion() -> None:
    stdio_cfg = MCPServerConfig(transport="stdio", command="zotero-mcp", args=["--stdio"])
    assert stdio_cfg.command == "zotero-mcp"

    http_cfg = MCPServerConfig(transport="streamable_http", url="http://localhost:8024/mcp")
    assert http_cfg.url == "http://localhost:8024/mcp"

    with pytest.raises(ValidationError):
        MCPServerConfig(transport="stdio", command=None, url="http://bad")

    with pytest.raises(ValidationError):
        MCPServerConfig(transport="streamable_http", command="zotero-mcp", url=None)


def test_load_records_strips_reference_fields_and_shards(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    rows = [{"record_id": f"r{i}", "content": f"text {i}", "ground_truth": f"gt_{i}", "speaker": f"sp_{i}"} for i in range(5)]
    corpus.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    recs = load_records(corpus, reference_fields=["ground_truth"])
    assert len(recs) == 5
    assert all("ground_truth" not in r.metadata for r in recs)
    assert recs[0].metadata == {"speaker": "sp_0"}

    shard0 = load_records(corpus, reference_fields=["ground_truth"], shard_index=0, shard_count=2)
    shard1 = load_records(corpus, reference_fields=["ground_truth"], shard_index=1, shard_count=2)
    assert [r.record_id for r in shard0] == ["r0", "r2", "r4"]
    assert [r.record_id for r in shard1] == ["r1", "r3"]


def test_committed_schema_matches_collect_config_and_csv_corpus(tmp_path: Path) -> None:
    committed = json.loads(Path("schemas/buttermilk.schema.json").read_text(encoding="utf-8"))
    assert committed == export_config_schema()

    speech_yaml = tmp_path / "speech.yaml"
    speech_yaml.write_text(
        """# yaml-language-server: $schema=./schemas/buttermilk.schema.json
corpus: { uri: corpora/speeches.csv, id_field: id, content_field: target }
sink: observations/speech_sweep.jsonl.gz
reference_fields: [has_restrictive_law]
system_prompt: prompts/speech_system.md
prompts: [p/1.j2, p/2.j2]
repeats: 5
params: { temperature: 0.3, max_tokens: 1024 }
provider: { zdr: true, data_collection: deny }
endpoints:
  - { id: m1, kind: llm, model: anthropic/claude-sonnet-4 }
  - { id: m2, kind: llm, model: openai/gpt-4o }
""",
        encoding="utf-8",
    )
    raw = yaml.safe_load(speech_yaml.read_text(encoding="utf-8"))
    jsonschema.validate(instance=raw, schema=committed)

    csv_path = tmp_path / "speeches.csv"
    csv_path.write_text("id,target,has_restrictive_law,country\nsp1,Speech text,true,AU\n", encoding="utf-8")
    cfg = load_config(speech_yaml)
    assert isinstance(cfg.corpus, CorpusConfig)
    loaded = load_records(
        CorpusConfig(uri=str(csv_path), id_field=cfg.corpus.id_field, content_field=cfg.corpus.content_field),
        reference_fields=cfg.reference_fields,
    )
    assert len(loaded) == 1
    assert loaded[0].record_id == "sp1"
    assert loaded[0].content == "Speech text"
    assert loaded[0].metadata == {"country": "AU"}
