# SPDX-License-Identifier: GPL-3.0-or-later
"""Config strictness, prompt path resolution, hash determinism, and corpus edge cases."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import buttermilk
from buttermilk import BackoffConfig, GenerationParams, LLMEndpoint, Record
from buttermilk.config import CollectConfig, load_config
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio
REPO_ROOT = Path(__file__).resolve().parents[1]


def _endpoint(base_url: str, **kwargs: Any) -> LLMEndpoint:
    return LLMEndpoint(
        id="model_alias",
        model="vendor/model_alias",
        base_url=base_url,
        params=kwargs.pop("params", GenerationParams(temperature=0.0, max_tokens=8)),
        backoff=BackoffConfig(initial_delay_s=0.01, max_delay_s=0.02, max_attempts=1),
        **kwargs,
    )


def _yaml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "buttermilk.yaml"
    path.write_text(body, encoding="utf-8")
    return path


BASE_YAML = """corpus: corpus.jsonl
sink: out/obs.jsonl
params: { temperature: 0.0, max_tokens: 8 }
endpoints:
  - { id: model_alias, model: vendor/model_alias, base_url: "http://127.0.0.1:9" }
"""


@pytest.mark.parametrize(
    ("snippet", "match"),
    [
        ("temprature: 0.1\n", "temprature"),
        ("endpoints:\n  - { id: a, model: m, base_url: 'http://x', paramz: {} }\n", "paramz"),
    ],
)
def test_unknown_keys_fail(tmp_path: Path, snippet: str, match: str) -> None:
    body = BASE_YAML + snippet if not snippet.startswith("endpoints") else BASE_YAML.split("endpoints:", maxsplit=1)[0] + snippet
    with pytest.raises(ValidationError, match=match):
        load_config(_yaml(tmp_path, body))


def test_missing_generation_params_fail_and_have_no_default(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="GenerationParams"):
        load_config(_yaml(tmp_path, BASE_YAML.replace("params: { temperature: 0.0, max_tokens: 8 }\n", "")))
    with pytest.raises(ValidationError, match="max_tokens"):
        load_config(_yaml(tmp_path, BASE_YAML.replace("max_tokens: 8", "top_p: 0.5")))
    with pytest.raises(ValidationError, match="temperature"):
        GenerationParams(max_tokens=5)  # type: ignore[call-arg]


@pytest.mark.parametrize("value", ["${MISSING_VAR_XYZ}", "${lower}", "${VAR:-default}", "${{ secrets.X }}"])
def test_env_placeholder_strictness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.delenv("MISSING_VAR_XYZ", raising=False)
    body = BASE_YAML.replace('base_url: "http://127.0.0.1:9"', f'base_url: "http://127.0.0.1:9", api_key: "{value}"')
    with pytest.raises((ValueError, ValidationError)):
        load_config(_yaml(tmp_path, body))


def test_empty_env_var_is_treated_as_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMPTY_TOKEN", "")
    body = BASE_YAML.replace('base_url: "http://127.0.0.1:9"', 'base_url: "http://127.0.0.1:9", api_key: "${EMPTY_TOKEN}"')
    with pytest.raises(ValueError, match="EMPTY_TOKEN"):
        load_config(_yaml(tmp_path, body))


async def test_inline_prompt_templates_still_work(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res = await buttermilk.collect(
            records=[Record(record_id="a", content="hello")],
            endpoints=[_endpoint(srv.base_url)],
            sink=tmp_path / "obs.jsonl",
            system_prompt="Be brief.",
            prompts=["Classify: {{ content }}"],
            criteria=["clarity"],
        )
        body = srv.requests[0].json()
    assert res.ok_count == 1
    assert body["messages"][0]["content"].startswith("Be brief.")
    assert body["messages"][1]["content"] == "Classify: hello"


@pytest.mark.parametrize("field", ["prompts", "system_prompt", "criteria"])
async def test_missing_prompt_file_fails_instead_of_sending_the_path_as_the_prompt(tmp_path: Path, field: str) -> None:
    value: Any = "prompts/missing_file.j2" if field != "system_prompt" else "prompts/missing_system.md"
    if field != "system_prompt":
        value = [value]
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        with pytest.raises(FileNotFoundError, match="missing_"):
            await buttermilk.collect(
                records=[Record(record_id="a", content="hello")],
                endpoints=[_endpoint(srv.base_url)],
                sink=tmp_path / "obs.jsonl",
                **{field: value},
            )
        assert srv.requests == []


@pytest.mark.parametrize("site", ["system_prompt", "prompts", "criteria", "endpoint_system_prompt"])
@pytest.mark.parametrize("text", ["Use the codebook in codebook.md", "Rate yes/no using rubric.txt as the guide.", "clarity"])
async def test_one_line_prose_mentioning_a_file_is_literal_text(tmp_path: Path, site: str, text: str) -> None:
    """Strings with whitespace (or bare words with no separator or prompt suffix) are prompt text, not path typos."""
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res = await buttermilk.collect(
            records=[Record(record_id="a", content="hello")], sink=tmp_path / "obs.jsonl", **_site_kwargs(site, text, srv.base_url)
        )
        body = srv.requests[0].json()
    assert res.ok_count == 1
    sent = body["messages"][-1]["content"] if site == "prompts" else body["messages"][0]["content"]
    assert text in sent


@pytest.mark.parametrize(
    ("site", "typo"),
    [
        *[
            (site, typo)
            for site in ("system_prompt", "prompts", "endpoint_system_prompt")
            for typo in ("prompts/judge", "prompts\\judge", "judge.md")
        ],
        ("criteria", "judge.md"),
        ("criteria", "rubrics/hate.md"),
    ],
)
async def test_whitespace_free_path_typo_without_a_file_fails(tmp_path: Path, site: str, typo: str) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        with pytest.raises(FileNotFoundError, match="Prompt/criterion file not found"):
            await buttermilk.collect(
                records=[Record(record_id="a", content="hello")], sink=tmp_path / "obs.jsonl", dry_run=True, **_site_kwargs(site, typo, srv.base_url)
            )
        assert srv.requests == []


@pytest.mark.parametrize("label", ["hate/threatening", "yes/no", "self-harm/intent"])
async def test_slash_labels_are_valid_criteria(tmp_path: Path, label: str) -> None:
    """Moderation-style category names contain slashes; as criteria they are labels, not paths."""
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res = await buttermilk.collect(
            records=[Record(record_id="a", content="hello")], sink=tmp_path / "obs.jsonl", **_site_kwargs("criteria", label, srv.base_url)
        )
        body = srv.requests[0].json()
    assert res.ok_count == 1
    assert label in body["messages"][0]["content"]
    (obs,) = res.read_observations()
    assert obs.criterion == label


@pytest.mark.parametrize("site", ["system_prompt", "prompts", "criteria", "endpoint_system_prompt"])
async def test_existing_file_wins_even_when_its_name_has_spaces(tmp_path: Path, site: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "My Prompts").mkdir()
    (tmp_path / "My Prompts" / "judge prompt").write_text("FILE CONTENT {{ content }}", encoding="utf-8")
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        await buttermilk.collect(
            records=[Record(record_id="a", content="hello")],
            sink=tmp_path / "obs.jsonl",
            **_site_kwargs(site, "My Prompts/judge prompt", srv.base_url),
        )
        body = srv.requests[0].json()
    sent = json.dumps(body["messages"])
    assert "FILE CONTENT" in sent
    assert "My Prompts/judge prompt" not in sent


# Literal prompt text the OS cannot treat as a path. Pathlib's is_file() raises ENAMETOOLONG for these on
# Python 3.11-3.13 instead of returning False, so a long inline prompt used to crash collect(dry_run=True).
_LONG_MULTILINE = "".join(f"Rule {i}: " + "judge the text against the policy carefully " * 8 + "\n" for i in range(9))
_LONG_SINGLE_LINE = "Classify the item against the policy and explain briefly. " * 55
_WITH_NUL = "Be brief.\x00 Answer in one word."
_LITERAL_VALUES = {"long_multiline": _LONG_MULTILINE, "long_single_line": _LONG_SINGLE_LINE, "embedded_nul": _WITH_NUL}
_TEXT_SITES = ["system_prompt", "prompts", "criteria", "endpoint_system_prompt"]


def _site_kwargs(site: str, value: str, base_url: str) -> dict[str, Any]:
    if site == "endpoint_system_prompt":
        return {"endpoints": [_endpoint(base_url, system_prompt=value)]}
    kwargs: dict[str, Any] = {"endpoints": [_endpoint(base_url)]}
    kwargs[site] = [value] if site in {"prompts", "criteria"} else value
    return kwargs


def test_long_literals_really_exceed_os_name_limits() -> None:
    """Guard the fixtures: each long value has a single path component longer than NAME_MAX (255 on common filesystems)."""
    for value in (_LONG_MULTILINE, _LONG_SINGLE_LINE):
        assert len(value) > 2500
        assert max(len(part) for part in value.split("/")) > 255
    assert "\n" in _LONG_MULTILINE
    assert "\n" not in _LONG_SINGLE_LINE


@pytest.mark.parametrize("kind", sorted(_LITERAL_VALUES))
@pytest.mark.parametrize("site", _TEXT_SITES)
async def test_literal_prompt_text_that_cannot_be_a_path_is_sent_verbatim(tmp_path: Path, site: str, kind: str) -> None:
    value = _LITERAL_VALUES[kind]
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        kwargs = _site_kwargs(site, value, srv.base_url)
        dry = await buttermilk.collect(records=[Record(record_id="a", content="hello")], sink=tmp_path / "dry.jsonl", dry_run=True, **kwargs)
        assert dry.pending_count == 1
        res = await buttermilk.collect(records=[Record(record_id="a", content="hello")], sink=tmp_path / "obs.jsonl", **kwargs)
        body = srv.requests[0].json()
    assert res.ok_count == 1
    sent = body["messages"][-1]["content"] if site == "prompts" else body["messages"][0]["content"]
    assert value.strip() in sent


@pytest.mark.parametrize("site", _TEXT_SITES)
async def test_long_path_like_value_fails_as_a_missing_file_not_an_os_error(tmp_path: Path, site: str) -> None:
    value = "a" * 3000 + ".md"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        with pytest.raises(FileNotFoundError, match="Prompt/criterion file not found") as excinfo:
            await buttermilk.collect(
                records=[Record(record_id="a", content="hello")], sink=tmp_path / "obs.jsonl", dry_run=True, **_site_kwargs(site, value, srv.base_url)
            )
        assert srv.requests == []
    assert "too long" in str(excinfo.value)


async def test_overlong_output_schema_path_fails_as_missing_not_as_an_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"Output schema path not found.*too long"):
        await buttermilk.collect(
            records=[Record(record_id="a", content="hello")],
            endpoints=[_endpoint("http://127.0.0.1:9")],
            sink=tmp_path / "obs.jsonl",
            output_schema="schemas/" + "s" * 3000 + ".json",
            dry_run=True,
        )


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permission bits; root bypasses them")
@pytest.mark.parametrize("name", ["system.md", "system_prompt_without_suffix"])
@pytest.mark.parametrize("site", _TEXT_SITES)
async def test_unreadable_prompt_file_fails_loudly(tmp_path: Path, site: str, name: str) -> None:
    """A real prompt file the process may not stat must raise PermissionError, never be sent as its own path."""
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / name).write_text("Real prompt text.", encoding="utf-8")
    locked.chmod(0o000)
    try:
        with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
            with pytest.raises(PermissionError):
                await buttermilk.collect(
                    records=[Record(record_id="a", content="hello")],
                    sink=tmp_path / "obs.jsonl",
                    dry_run=True,
                    **_site_kwargs(site, str(locked / name), srv.base_url),
                )
            assert srv.requests == []
    finally:
        locked.chmod(0o755)


async def test_yaml_relative_paths_resolve_against_config_dir_including_sink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = tmp_path / "study"
    (study / "prompts").mkdir(parents=True)
    (study / "prompts" / "turn.j2").write_text("Item: {{ content }}", encoding="utf-8")
    (study / "corpus.jsonl").write_text('{"record_id": "a", "content": "hello"}\n', encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = study / "buttermilk.yaml"
        cfg.write_text(BASE_YAML.replace("http://127.0.0.1:9", srv.base_url) + "prompts: [prompts/turn.j2]\n", encoding="utf-8")
        res = await buttermilk.collect(cfg)
        assert srv.requests[0].json()["messages"][-1]["content"] == "Item: hello"
        # Re-running from another working directory must find the same sink and skip the done cell.
        monkeypatch.chdir(tmp_path)
        res2 = await buttermilk.collect(cfg)
    assert res.ok_count == 1
    assert res2.skipped_backfill == 1
    assert len(srv.requests) == 1
    assert list((study / "out").glob("obs.*.jsonl"))
    assert not (elsewhere / "out").exists()


async def test_duplicate_record_ids_fail_loudly(tmp_path: Path) -> None:
    corpus = tmp_path / "c.jsonl"
    corpus.write_text('{"record_id": "a", "content": "one"}\n{"record_id": "a", "content": "two"}\n', encoding="utf-8")
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        with pytest.raises(ValueError, match="Duplicate record_id"):
            await buttermilk.collect(corpus=str(corpus), endpoints=[_endpoint(srv.base_url)], sink=tmp_path / "obs.jsonl")
        with pytest.raises(ValueError, match="Duplicate record_id"):
            await buttermilk.collect(
                records=[Record(record_id="a", content="x"), Record(record_id="a", content="x")],
                endpoints=[_endpoint(srv.base_url)],
                sink=tmp_path / "obs.jsonl",
            )
        assert srv.requests == []


async def test_unicode_large_and_empty_records_and_gzip_corpus_and_sink(tmp_path: Path) -> None:
    rows = [
        {"record_id": "unicode-é中🙂", "content": "Ünïcödé — 中文 — العربية — 🙂\u200b\nline2"},
        {"record_id": "large", "content": "x" * 300_000},
        {"record_id": "empty", "content": ""},
    ]
    corpus = tmp_path / "corpus.jsonl.gz"
    corpus.write_bytes(gzip.compress("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")))

    def echo(req: Any) -> Reply:
        user = req.json()["messages"][-1]["content"]
        return Reply.json(chat_completion(user[:50]))

    with serve(echo) as srv:
        res = await buttermilk.collect(corpus=str(corpus), endpoints=[_endpoint(srv.base_url)], sink=tmp_path / "out" / "obs.jsonl.gz")
        sent = {json.loads(r.body)["messages"][-1]["content"] for r in srv.requests}
    assert res.ok_count == 3
    assert sent == {r["content"] for r in rows}
    parts = list((tmp_path / "out").glob("obs.*.jsonl.gz"))
    assert parts
    lines = [json.loads(line) for p in parts for line in gzip.decompress(p.read_bytes()).decode("utf-8").splitlines()]
    assert {line["record_id"] for line in lines} == {r["record_id"] for r in rows}
    by_id = {line["record_id"]: line for line in lines}
    assert by_id["unicode-é中🙂"]["raw_response"]["choices"][0]["message"]["content"] == rows[0]["content"][:50]


async def test_empty_corpus_runs_zero_calls_and_still_writes_manifest(tmp_path: Path) -> None:
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("", encoding="utf-8")
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        res = await buttermilk.collect(corpus=str(corpus), endpoints=[_endpoint(srv.base_url)], sink=tmp_path / "obs.jsonl")
        assert srv.requests == []
    assert res.observations_written == 0
    assert list((tmp_path / "manifests").glob("manifest_*.json"))


_HASH_SCRIPT = """
import json, sys
import buttermilk
from buttermilk.schemas import compute_request_hash
recs = buttermilk.load_records(sys.argv[1], reference_fields=["gold"])
print(json.dumps({
    "records": [[r.record_id, r.record_hash, [p.sha256 for p in r.part_hashes]] for r in recs],
    "request": compute_request_hash("sys", "{{ content }}", "clarity", {"type": "object", "properties": {"b": {}, "a": {}}}),
}))
"""


def test_hashes_are_deterministic_across_processes_and_hash_seeds(tmp_path: Path) -> None:
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(
        json.dumps({"record_id": "a", "content": "héllo", "gold": "x", "meta": {"z": 1, "a": [1.5, None, "é"]}})
        + "\n"
        + json.dumps({"record_id": "b", "content": [{"type": "text", "text": "hi"}, {"type": "image_ref", "uri": "file:///x.png"}]})
        + "\n",
        encoding="utf-8",
    )
    outputs = []
    for seed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run([sys.executable, "-c", _HASH_SCRIPT, str(corpus)], env=env, capture_output=True, text=True, check=True, cwd=REPO_ROOT)
        outputs.append(out.stdout)
    assert outputs[0] == outputs[1] == outputs[2]
    first = json.loads(outputs[0])
    assert first["records"][0][1] == buttermilk.load_records(str(corpus), reference_fields=["gold"])[0].record_hash
    # The reference label must not influence the stimulus hash.
    unlabelled = tmp_path / "u.jsonl"
    unlabelled.write_text(json.dumps({"record_id": "a", "content": "héllo", "meta": {"a": [1.5, None, "é"], "z": 1}}) + "\n", encoding="utf-8")
    assert buttermilk.load_records(str(unlabelled))[0].record_hash == first["records"][0][1]


def test_collect_config_json_round_trip_is_identical() -> None:
    cfg = CollectConfig.model_validate(
        {"corpus": "c.jsonl", "sink": "s.jsonl", "params": {"temperature": 0.2, "max_tokens": 5}, "endpoints": [{"id": "a", "model": "m"}]}
    )
    assert CollectConfig.model_validate_json(cfg.model_dump_json()) == cfg


async def test_collect_refuses_mcp_servers_it_would_silently_ignore(tmp_path: Path) -> None:
    """collect() has no MCP integration; accepting mcp_servers and doing nothing would mislead researchers."""
    mcp = {"corpus": buttermilk.MCPServerConfig(transport="stdio", command="corpus-mcp")}
    with pytest.raises(NotImplementedError, match="mcp_servers"):
        await buttermilk.collect(
            records=[Record(record_id="a", content="x")],
            endpoints=[_endpoint("http://127.0.0.1:9")],
            sink=tmp_path / "o.jsonl",
            mcp_servers=mcp,
            dry_run=True,
        )
    # The config model still validates it, so study tooling can read cfg.mcp_servers itself.
    cfg = CollectConfig.model_validate(
        {"corpus": "c", "sink": "s", "params": {"temperature": 0, "max_tokens": 1}, "endpoints": [{"id": "a", "model": "m"}], "mcp_servers": mcp}
    )
    assert cfg.mcp_servers["corpus"].command == "corpus-mcp"
