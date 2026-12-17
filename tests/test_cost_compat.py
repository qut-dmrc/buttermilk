# SPDX-License-Identifier: GPL-3.0-or-later
"""Adding token classes and costs changes no endpoint identity and keeps earlier sinks readable and resumable."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

import buttermilk
from buttermilk.cli import app
from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.anyio

_CONFIG = """corpus: corpus.jsonl
sink: out/
params: { temperature: 0.0, max_tokens: 64, reasoning_effort: medium }
endpoints:
  - { id: gem, model: google/model-a, base_url: "https://example.test/v1" }
  - { id: mis, model: model-b, chat_url: "https://example.test/v1/models/model-b:rawPredict" }
"""

# config_hash values computed for _CONFIG before prices or token classes existed. Price data is never part of an
# endpoint's identity, so updating it cannot block resume or re-run paid-for cells.
_PINNED_CONFIG_HASHES = {
    "gem": "036373d87c8aca93335218336171f36ac5d192cdcfc6d58a5cc94f22f02bcb3c",
    "mis": "fb81e0824cabfcd5988a87ce3ff76cd72ed4967a986bf532fc8df39d2eae1018",
}


def _study(tmp_path: Path) -> Path:
    (tmp_path / "corpus.jsonl").write_text('{"record_id": "r1", "content": "hello"}\n', encoding="utf-8")
    cfg = tmp_path / "buttermilk.yaml"
    cfg.write_text(_CONFIG, encoding="utf-8")
    return cfg


async def test_config_hash_is_unchanged(tmp_path: Path) -> None:
    res = await buttermilk.collect(_study(tmp_path), dry_run=True)
    assert {k: v.config_hash for k, v in res.manifest.endpoints.items()} == _PINNED_CONFIG_HASHES


def _reply(_: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
    )


def _downgrade_sink_to_v2_0(sink_dir: Path) -> None:
    """Rewrite a sink exactly as v2.0.0 wrote it: no token classes, no cost, no price provenance."""
    for part in sink_dir.glob("observations/**/*.jsonl.gz"):
        rows = [json.loads(line) for line in gzip.decompress(part.read_bytes()).decode("utf-8").splitlines()]
        for row in rows:
            del row["tokens"], row["cost"]
            row["schema_version"] = "2.0.0"
        part.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")))
    for path in sink_dir.glob("manifests/*.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        del manifest["prices"]
        manifest["schema_version"] = "2.0.0"
        for ep in manifest["endpoints"].values():
            del ep["prices"]
        path.write_text(json.dumps(manifest), encoding="utf-8")


async def test_rows_written_before_costs_existed_load_and_resume(tmp_path: Path) -> None:
    cfg = _study(tmp_path)
    first = await buttermilk.collect(cfg, transport=httpx.MockTransport(_reply))
    assert first.ok_count == 2
    _downgrade_sink_to_v2_0(tmp_path / "out")

    old = buttermilk.ObservationSink(tmp_path / "out").read_observations_sync()
    assert len(old) == 2
    assert all(o.tokens is None and o.cost is None and o.schema_version == "2.0.0" for o in old)

    def no_calls(request: httpx.Request) -> httpx.Response:
        msg = f"resume must not re-call {request.url}"
        raise AssertionError(msg)

    resumed = await buttermilk.collect(cfg, transport=httpx.MockTransport(no_calls))
    assert (resumed.skipped_backfill, resumed.pending_count) == (2, 0)


def test_cli_summary_shows_run_cost_and_unknown_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _study(tmp_path)
    res = CliRunner().invoke(app, ["collect", "--config", str(cfg), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "cost_usd=0 cost_unknown=0" in res.output


def test_cli_summary_shows_unknown_when_no_cost_is_known(tmp_path: Path) -> None:
    (tmp_path / "corpus.jsonl").write_text('{"record_id": "r1", "content": "hello"}\n', encoding="utf-8")
    cfg = tmp_path / "buttermilk.yaml"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg.write_text(
            f"corpus: corpus.jsonl\nsink: out/\nparams: {{ temperature: 0.0, max_tokens: 8 }}\n"
            f'endpoints:\n  - {{ id: local, model: unlisted-model, base_url: "{srv.base_url}" }}\n',
            encoding="utf-8",
        )
        res = CliRunner().invoke(app, ["collect", "--config", str(cfg)])
    assert res.exit_code == 0, res.output
    assert "cost_usd=unknown cost_unknown=1" in res.output  # not cost_usd=0: nothing was priced


async def test_run_totals_sum_known_costs_and_count_unknown(tmp_path: Path) -> None:
    res = await buttermilk.collect(_study(tmp_path), transport=httpx.MockTransport(_reply))
    # example.test is not in any price data: both rows have counts but no price.
    assert (res.cost_usd, res.cost_unknown) == (None, 2)
    assert all(o.tokens is not None and o.tokens["total_tokens"] == 5 for o in res.read_observations())
