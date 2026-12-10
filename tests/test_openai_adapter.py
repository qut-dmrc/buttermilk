# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate 2 unit tests for buttermilk.adapters.openai."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from buttermilk.adapters.openai import OpenAIAdapter
from buttermilk.config import GenerationParams, LLMEndpoint, OpenRouterProviderConfig
from buttermilk.schemas import ExecutionEnvMetadata, Record, ResolvedEndpoint, RunManifest


def _manifest() -> RunManifest:
    return RunManifest(
        manifest_id="man_1",
        run_id="run_1",
        created_at=datetime.now(tz=UTC),
        buttermilk_version="2.0.0",
        study_git_sha="deadbeef",
        uv_lock_hash="cafebabe",
        endpoints={
            "flagship": ResolvedEndpoint(
                endpoint_kind="llm",
                adapter="openai_compatible",
                base_url="https://openrouter.ai/api/v1",
                model_or_path="anthropic/flagship",
                config_hash="0" * 64,
            )
        },
        execution_env=ExecutionEnvMetadata(
            runner_type="local",
            concurrency=4,
            backoff={"initial_delay_s": 1.0, "max_delay_s": 60.0, "max_attempts": 5},
            python_version="3.11.2",
            os_platform="Linux",
        ),
    )


def test_prefix_clean_cache_control_ordering_and_openrouter_gating() -> None:
    ep = LLMEndpoint(
        id="flagship",
        model="anthropic/flagship",
        params=GenerationParams(temperature=0.2, max_tokens=512),
        provider=OpenRouterProviderConfig(zdr=True, data_collection="deny"),
    )
    adapter = OpenAIAdapter(ep, params=ep.params, provider=ep.provider, reference_fields=("ground_truth",))
    rec = Record(record_id="r1", content="Evaluate text", metadata={"speaker": "MP1"})

    long_prefix = "Instruction block. " * 300  # > 4096 chars -> exceeds token floor
    payload = adapter.build_payload(
        rec,
        _manifest(),
        system_block=long_prefix,
        prompt_template="Criterion: {{ criterion }}\nText: {{ content }}",
        criterion="clarity",
    )
    assert payload["provider"] == {"zdr": True, "data_collection": "deny"}
    assert "top_p" not in payload
    assert "seed" not in payload
    assert payload["messages"][0]["role"] == "system"
    assert isinstance(payload["messages"][0]["content"], list)
    assert payload["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][1] == {"role": "user", "content": "Criterion: clarity\nText: Evaluate text"}

    # Below token floor omits cache_control
    short_payload = adapter.build_payload(rec, _manifest(), system_block="Short system", prompt_template="{{ content }}")
    assert short_payload["messages"][0] == {"role": "system", "content": "Short system"}


def test_local_endpoint_gates_off_provider_and_cache_control_and_rejects_leaks() -> None:
    local_ep = LLMEndpoint(
        id="local_fast",
        model="local/fast",
        base_url="http://localhost:11434/v1",
        params=GenerationParams(temperature=0.0, max_tokens=64, top_p=0.9, seed=42),
    )
    # Even if top-level CollectConfig.provider was passed, adapter gates it off on non-OpenRouter base_url
    adapter = OpenAIAdapter(
        local_ep,
        params=local_ep.params,
        provider=OpenRouterProviderConfig(zdr=True),
        reference_fields=("ground_truth",),
    )
    rec = Record(record_id="r1", content="Hello", metadata={"speaker": "A"})
    payload = adapter.build_payload(rec, _manifest(), system_block="Sys " * 1500, prompt_template="{{ content }}")
    assert "provider" not in payload
    assert payload["top_p"] == 0.9
    assert payload["seed"] == 42
    assert isinstance(payload["messages"][0]["content"], str)

    leaking_rec = Record(record_id="r_leak", content="Hello", metadata={"ground_truth": "unsafe"})
    with pytest.raises(ValueError, match="ground_truth"):
        adapter.build_payload(leaking_rec, _manifest(), system_block="Sys", prompt_template="{{ content }}")


def test_parse_response_does_not_mutate_raw_response() -> None:
    ep = LLMEndpoint(id="flagship", model="openai/mid-tier", params=GenerationParams(temperature=0.0, max_tokens=128))
    adapter = OpenAIAdapter(ep, params=ep.params)
    raw = {
        "id": "resp-1",
        "model": "openai/mid-tier",
        "choices": [{"message": {"role": "assistant", "content": '{"label": "ok"}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.0001},
    }
    raw_snapshot = {
        "id": "resp-1",
        "model": "openai/mid-tier",
        "choices": [{"message": {"role": "assistant", "content": '{"label": "ok"}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.0001},
    }
    schema = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"], "additionalProperties": False}

    parsed = adapter.parse_response(raw, output_schema=schema)
    assert raw == raw_snapshot
    assert parsed.parsed_output == {"label": "ok"}
    assert parsed.usage == {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.0001}
    assert parsed.provider_model_id == "openai/mid-tier"
