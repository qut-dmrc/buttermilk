# SPDX-License-Identifier: GPL-3.0-or-later
"""The installed `buttermilk` console script, run as a real subprocess against a loopback server."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.wire_server import Reply, chat_completion, serve

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = str(Path(sys.executable).parent / "buttermilk")


def _study(tmp_path: Path, base_url: str, n: int = 5, extra: str = "") -> Path:
    (tmp_path / "corpus.jsonl").write_text(
        "".join(json.dumps({"record_id": f"r{i}", "content": f"text {i}", "gold": f"GOLD{i}"}) + "\n" for i in range(n)), encoding="utf-8"
    )
    cfg = tmp_path / "buttermilk.yaml"
    cfg.write_text(
        f"""corpus: corpus.jsonl
sink: out/obs.jsonl
reference_fields: [gold]
prompts: ["Item: {{{{ content }}}}"]
params: {{ temperature: 0.0, max_tokens: 8 }}
backoff: {{ initial_delay_s: 0.01, max_delay_s: 0.02, max_attempts: 2 }}
endpoints:
  - {{ id: model_alias, model: vendor/model_alias, base_url: "{base_url}", api_key: "${{BM_TEST_TOKEN}}" }}
{extra}""",
        encoding="utf-8",
    )
    return cfg


def _run(args: list[str], *, env_extra: dict[str, str] | None = None, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "BM_TEST_TOKEN": "tok-SECRET-cli-123", **(env_extra or {})}
    return subprocess.run([CLI, *args], capture_output=True, text=True, env=env, cwd=cwd, timeout=120, check=False)


def test_dry_run_makes_no_network_calls_and_writes_nothing(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = _study(tmp_path, srv.base_url)
        proc = _run(["collect", "--config", str(cfg), "--dry-run"], cwd=tmp_path)
        assert srv.requests == []
    assert proc.returncode == 0, proc.stderr
    assert "dry_run=True pending=5" in proc.stdout
    assert not (tmp_path / "out").exists()
    assert "tok-SECRET-cli-123" not in proc.stdout + proc.stderr


def test_smoke_runs_n_records_end_to_end_then_full_run_backfills_the_rest(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = _study(tmp_path, srv.base_url)
        smoke = _run(["collect", "--config", str(cfg), "--smoke", "2"], cwd=tmp_path)
        assert smoke.returncode == 0, smoke.stderr
        assert len(srv.requests) == 2
        assert all(r.headers["authorization"] == "Bearer tok-SECRET-cli-123" for r in srv.requests)
        assert all(b"GOLD" not in r.body for r in srv.requests)
        full = _run(["collect", "--config", str(cfg)], cwd=REPO_ROOT)
        assert full.returncode == 0, full.stderr
        assert len(srv.requests) == 5
    assert "skipped=2" in full.stdout
    assert len(list((tmp_path / "out" / "manifests").glob("*.json"))) == 2
    written = (tmp_path / "out").glob("obs.*.jsonl")
    lines = [json.loads(line) for p in written for line in p.read_text(encoding="utf-8").splitlines()]
    assert sorted(line["record_id"] for line in lines) == [f"r{i}" for i in range(5)]
    blob = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "out").rglob("*.json*"))
    assert "tok-SECRET-cli-123" not in blob + smoke.stderr + full.stderr + full.stdout


def test_exit_code_2_when_observations_failed(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json({"error": {"message": "no such model"}}, status=404)) as srv:
        cfg = _study(tmp_path, srv.base_url, n=3)
        proc = _run(["collect", "--config", str(cfg)], cwd=tmp_path)
        assert len(srv.requests) == 3
    assert proc.returncode == 2, proc.stderr
    assert "ok=0 error=3" in proc.stdout


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda s: s.replace("max_tokens: 8", "max_tokens: 8, temprature: 1"), "temprature"),
        (lambda s: s.replace("params: { temperature: 0.0, max_tokens: 8 }\n", ""), "GenerationParams"),
        (lambda s: s.replace("${BM_TEST_TOKEN}", "${BM_UNSET_TOKEN}"), "BM_UNSET_TOKEN"),
        (lambda s: s.replace("reference_fields: [gold]", "reference_fields: [golden]"), "golden"),
    ],
    ids=["unknown-key", "missing-params", "missing-env", "unknown-reference-field"],
)
def test_exit_code_1_on_invalid_setup_with_no_calls(tmp_path: Path, mutate: object, needle: str) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        cfg = _study(tmp_path, srv.base_url)
        cfg.write_text(mutate(cfg.read_text(encoding="utf-8")), encoding="utf-8")  # type: ignore[operator]
        proc = _run(["collect", "--config", str(cfg)], cwd=tmp_path, env_extra={"BM_UNSET_TOKEN": ""})
        assert srv.requests == []
    assert proc.returncode == 1
    assert needle in proc.stderr
    assert "tok-SECRET-cli-123" not in proc.stderr + proc.stdout


def test_sigterm_flushes_completed_observations_and_exits_130(tmp_path: Path) -> None:
    with serve(lambda _: Reply.json(chat_completion("ok"), delay_s=0.05)) as srv:
        cfg = _study(tmp_path, srv.base_url, n=200, extra="concurrency: 2\n")
        proc = subprocess.Popen(
            [CLI, "collect", "--config", str(cfg)],
            cwd=tmp_path,
            env={**os.environ, "BM_TEST_TOKEN": "tok"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 30
        while len(srv.requests) < 20 and time.monotonic() < deadline:
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=30)
        answered = len(srv.requests)
    assert proc.returncode == 130, err[-2000:]
    lines = [line for p in (tmp_path / "out").glob("obs.*.jsonl") for line in p.read_text(encoding="utf-8").splitlines()]
    assert answered - 2 <= len(lines) <= answered
    assert len({json.loads(line)["record_id"] for line in lines}) == len(lines)


def test_python_dash_m_entrypoint() -> None:
    proc = subprocess.run([sys.executable, "-m", "buttermilk", "--help"], capture_output=True, text=True, check=False, cwd=REPO_ROOT)
    assert proc.returncode == 0
    assert "collect" in proc.stdout
