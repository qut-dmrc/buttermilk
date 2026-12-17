# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate 2 offline end-to-end tests for buttermilk.collect(...) using httpx.MockTransport."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

import buttermilk
from buttermilk.sink import ObservationSink

pytestmark = pytest.mark.anyio


def _write_study_fixture(tmp_path: Path, *, cache_floor_prefix: bool = False) -> Path:
    (tmp_path / "prompts").mkdir()
    sys_text = ("Static rubric codebook. " * 250) if cache_floor_prefix else "Classify text cleanly."
    (tmp_path / "prompts" / "system.md").write_text(sys_text, encoding="utf-8")
    (tmp_path / "prompts" / "turn.j2").write_text("Criterion: {{ criterion }}\nItem: {{ content }}", encoding="utf-8")
    (tmp_path / "prompts" / "out.schema.json").write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
                "additionalProperties": False,
            }
        ),
        encoding="utf-8",
    )
    rows = [{"record_id": f"rec_{i}", "content": f"Sample content {i}", "ground_truth": f"secret_{i}", "speaker": f"sp_{i}"} for i in range(4)]
    (tmp_path / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg_path = tmp_path / "buttermilk.yaml"
    cfg_path.write_text(
        f"""corpus: {tmp_path / "corpus.jsonl"}
sink: {tmp_path / "observations" / "sweep.jsonl.gz"}
reference_fields: [ground_truth]
system_prompt: {tmp_path / "prompts" / "system.md"}
prompts: [{tmp_path / "prompts" / "turn.j2"}]
output_schema: {tmp_path / "prompts" / "out.schema.json"}
criteria: [clarity, accuracy]
repeats: 1
concurrency: 2
backoff: {{ initial_delay_s: 0.001, max_delay_s: 0.01, max_attempts: 2 }}
params: {{ temperature: 0.1, max_tokens: 64 }}
provider: {{ zdr: true, data_collection: deny }}
endpoints:
  - {{ id: flagship, kind: llm, model: anthropic/flagship }}
  - {{ id: fast, kind: llm, model: openai/fast }}
""",
        encoding="utf-8",
    )
    return cfg_path


async def test_dry_run_makes_zero_network_calls_and_writes_nothing(tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret-token")
    cfg_path = _write_study_fixture(tmp_path)
    called = 0

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called += 1
        msg = f"Network must not be called during --dry-run: {request.url}"
        raise AssertionError(msg)

    res = await buttermilk.collect(cfg_path, dry_run=True, transport=httpx.MockTransport(fail_if_called))
    assert res.dry_run is True
    assert res.pending_count == 16  # 2 endpoints * 2 criteria * 1 prompt * 4 records * 1 repeat
    assert res.observations_written == 0
    assert called == 0
    assert not (tmp_path / "observations").exists()
    assert not (isolated_home / ".cache" / "buttermilk").exists()
    assert "or-secret-token" not in res.manifest.model_dump_json()


async def test_prefix_major_order_verbatim_raw_response_and_backfill_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret-token")
    cfg_path = _write_study_fixture(tmp_path, cache_floor_prefix=True)
    call_order: list[tuple[str, str]] = []
    fail_once_for_rec3 = True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fail_once_for_rec3
        body = json.loads(request.content.decode("utf-8"))
        assert "ground_truth" not in request.content.decode("utf-8")
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"
        model = body["model"]
        user_text = body["messages"][1]["content"]
        call_order.append((model, user_text))

        if model == "anthropic/flagship":
            assert isinstance(body["messages"][0]["content"], list)
            assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}

        if model == "openai/fast" and "Sample content 3" in user_text and fail_once_for_rec3:
            fail_once_for_rec3 = False
            return httpx.Response(400, json={"error": {"message": "bad payload", "code": 400}})

        return httpx.Response(
            200,
            json={
                "id": f"resp-{len(call_order)}",
                "model": model,
                "choices": [{"message": {"content": '{"label": "pass"}'}}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 4},
            },
        )

    transport = httpx.MockTransport(handler)
    res1 = await buttermilk.collect(cfg_path, transport=transport)
    assert res1.ok_count == 15
    assert res1.error_count == 1
    assert res1.observations_written == 16

    # Verify prefix-major ordering: all 8 flagship calls before any fast call, and criteria grouped within endpoint
    first_eight_models = [m for m, _ in call_order[:8]]
    last_eight_models = [m for m, _ in call_order[8:]]
    assert first_eight_models == ["anthropic/flagship"] * 8
    assert last_eight_models == ["openai/fast"] * 8
    assert all("Criterion: clarity" in txt for _, txt in call_order[:4])
    assert all("Criterion: accuracy" in txt for _, txt in call_order[4:8])

    part_files_before = sorted((tmp_path / "observations").glob("sweep*.jsonl.gz"))
    assert len(part_files_before) == 1
    sha_before = hashlib.sha256(part_files_before[0].read_bytes()).hexdigest()

    # Re-run backfill: executes ONLY the 1 failed cell and never mutates prior file
    call_order.clear()
    res2 = await buttermilk.collect(cfg_path, transport=transport)
    assert res2.skipped_backfill == 15
    assert res2.observations_written == 1
    assert res2.ok_count == 1
    assert res2.error_count == 0
    assert len(call_order) == 1
    assert hashlib.sha256(part_files_before[0].read_bytes()).hexdigest() == sha_before

    # Third run executes zero calls
    call_order.clear()
    res3 = await buttermilk.collect(cfg_path, transport=transport)
    assert res3.skipped_backfill == 16
    assert res3.observations_written == 0
    assert len(call_order) == 0
    assert len(res3.read_observations(all_existing=True)) == 16


async def test_cots_http_endpoint_isolation_skips_llm_prompt_multiplication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COTS_TOKEN", "cots-tok")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg_path = _write_study_fixture(tmp_path)

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json={"toxicity": 0.05})

    async def cots_check(rec: buttermilk.Record, client: httpx.AsyncClient) -> dict[str, object]:
        return (await client.post("https://cots.test/score", json={"id": rec.record_id})).raise_for_status().json()

    cots_ep = buttermilk.http_endpoint(
        cots_check,
        endpoint_kind="cots",
        headers={"Authorization": "Bearer ${COTS_TOKEN}"},
        repeats=1,
    )
    # Overrides LLM endpoints from YAML without requiring OPENROUTER_API_KEY or multiplying over prompts/criteria
    res = await buttermilk.collect(cfg_path, endpoints=[cots_ep], smoke=2, transport=httpx.MockTransport(handler))
    assert res.ok_count == 2
    assert len(calls) == 2
    obs = res.read_observations()
    assert all(o.endpoint_kind == "cots" for o in obs)
    assert all(o.request_hash is None and o.criterion is None and o.prompt_id is None for o in obs)
    assert res.manifest.endpoints["cots_check"].base_url is None


async def test_python_only_rest_and_schema_validation_error_preserves_raw_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AVAIL_TOKEN", "rest-tok")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-tok")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.rest.test":
            return httpx.Response(200, json={"providers": ["netflix"], "movie_id": 42})
        # Return invalid schema output for LLM endpoint
        return httpx.Response(
            200,
            json={"id": "bad-schema", "model": "openai/fast", "choices": [{"message": {"content": '{"wrong_key": 1}'}}]},
        )

    async def fetch_avail(rec: buttermilk.Record, client: httpx.AsyncClient) -> dict[str, object]:
        return (await client.get(f"https://api.rest.test/movie/{rec.metadata['tmdb_id']}")).raise_for_status().json()

    rest_ep = buttermilk.http_endpoint(
        fetch_avail,
        endpoint_kind="rest",
        headers={"Authorization": "Bearer ${AVAIL_TOKEN}"},
    )
    rec = buttermilk.Record(record_id="m1", content="Movie A", metadata={"tmdb_id": 42})
    res_rest = await buttermilk.collect(
        records=[rec],
        endpoints=[rest_ep],
        sink=tmp_path / "rest_obs",
        backfill=False,
        transport=httpx.MockTransport(handler),
    )
    assert res_rest.ok_count == 1
    assert res_rest.read_observations()[0].raw_response == {"providers": ["netflix"], "movie_id": 42}

    # Verify leaking record passed via records=... fails loudly
    leaking = buttermilk.Record(record_id="leak", content="x", metadata={"ground_truth": "gold"})
    with pytest.raises(ValueError, match="ground_truth"):
        await buttermilk.collect(
            records=[leaking],
            endpoints=[rest_ep],
            reference_fields=["ground_truth"],
            sink=tmp_path / "leak_obs",
            transport=httpx.MockTransport(handler),
        )

    # Verify schema validation failure emits status='error' AND preserves untouched raw_response
    llm_ep = buttermilk.LLMEndpoint(
        id="fast",
        model="openai/fast",
        params=buttermilk.GenerationParams(temperature=0.0, max_tokens=32),
    )
    res_llm = await buttermilk.collect(
        records=[rec],
        endpoints=[llm_ep],
        output_schema={"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]},
        sink=tmp_path / "llm_obs",
        transport=httpx.MockTransport(handler),
    )
    assert res_llm.ok_count == 0
    assert res_llm.invalid_output_count == 1

    all_obs = await ObservationSink(tmp_path / "llm_obs").read_observations()
    assert len(all_obs) == 1
    assert all_obs[0].status == "error"
    assert all_obs[0].error_type == "ValidationError"
    assert all_obs[0].raw_response == {
        "id": "bad-schema",
        "model": "openai/fast",
        "choices": [{"message": {"content": '{"wrong_key": 1}'}}],
    }

    # Verify smoke=2 slices LLM corpus to first 2 records
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "smoke", "model": "openai/fast", "choices": [{"message": {"content": "ok"}}]})

    smoke_corpus = [buttermilk.Record(record_id=f"s{i}", content=f"text {i}") for i in range(5)]
    res_smoke = await buttermilk.collect(
        records=smoke_corpus,
        endpoints=[llm_ep],
        smoke=2,
        sink=tmp_path / "smoke_obs",
        transport=httpx.MockTransport(ok_handler),
    )
    assert res_smoke.ok_count == 2
    assert [o.record_id for o in res_smoke.read_observations()] == ["s0", "s1"]
