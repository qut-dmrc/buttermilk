# SPDX-License-Identifier: GPL-3.0-or-later
"""The installed `buttermilk` console script, run as a real subprocess against a loopback server."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from buttermilk.cli import app
from tests.wire_server import Reply, WireRequest, chat_completion, serve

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
    assert "ok=0 refusal=0 invalid_output=0 error=3" in proc.stdout
    assert "re-run the same command to retry only those cells" in proc.stderr


def test_exit_code_2_after_no_backfill_tells_you_to_drop_the_flag(tmp_path: Path) -> None:
    """Re-running the same --no-backfill command would re-pay for every cell, not just the failed ones."""
    with serve(lambda _: Reply.json({"error": {"message": "no such model"}}, status=404)) as srv:
        cfg = _study(tmp_path, srv.base_url, n=2)
        proc = _run(["collect", "--config", str(cfg), "--no-backfill"], cwd=tmp_path)
    assert proc.returncode == 2, proc.stderr
    assert "re-run without --no-backfill to retry only those cells" in proc.stderr


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda s: s.replace("reference_fields: [gold]", "reference_fields: [gold]\nconcurency: 2"), "concurency"),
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


@pytest.mark.parametrize(
    ("sig", "code", "sigint_ignored"),
    [(signal.SIGTERM, 143, False), (signal.SIGTERM, 143, True), (signal.SIGINT, 130, False)],
    ids=["sigterm", "sigterm-with-sigint-ignored", "sigint"],
)
def test_signal_flushes_completed_observations_and_exits_with_the_signal_code(tmp_path: Path, sig: int, code: int, sigint_ignored: bool) -> None:
    """SIGTERM must stop the run even when SIGINT is inherited as ignored (e.g. `buttermilk collect ... &` in a script)."""
    held = threading.Event()

    def responder(req: WireRequest) -> Reply:
        idx = int(req.json()["messages"][-1]["content"].rsplit(" ", 1)[-1])
        return Reply.json(chat_completion("ok"), gate=held if idx >= 20 else None)

    def _ignore_sigint() -> None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)

    with serve(responder) as srv:
        cfg = _study(tmp_path, srv.base_url, n=200, extra="concurrency: 2\n")
        proc = subprocess.Popen(
            [CLI, "collect", "--config", str(cfg)],
            cwd=tmp_path,
            env={**os.environ, "BM_TEST_TOKEN": "tok"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=_ignore_sigint if sigint_ignored else None,  # noqa: PLW1509 - test-only, single-threaded at fork
        )
        try:
            # 20 records are answered; the next 2 are held in flight, so the signal lands mid-run, deterministically.
            assert _wait_for(lambda: len(srv.requests) == 22), "the CLI never reached the held requests"
            proc.send_signal(sig)
            _, err = proc.communicate(timeout=30)
        finally:
            held.set()
            if proc.poll() is None:
                proc.kill()
    assert proc.returncode == code, err[-2000:]
    assert "Interrupted" in err
    assert sorted(r["record_id"] for r in _rows(tmp_path / "out")) == sorted(f"r{i}" for i in range(20))


def test_cli_restores_the_previous_sigterm_handler(tmp_path: Path) -> None:
    def sentinel(_signum: int, _frame: object) -> None:
        return None

    previous = signal.signal(signal.SIGTERM, sentinel)
    try:
        with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
            cfg = _study(tmp_path, srv.base_url, n=1)
            result = CliRunner().invoke(app, ["collect", "--config", str(cfg)], env={"BM_TEST_TOKEN": "tok"})
        assert result.exit_code == 0, result.output
        assert signal.getsignal(signal.SIGTERM) is sentinel
    finally:
        signal.signal(signal.SIGTERM, previous)


def _rows(out_dir: Path) -> list[dict[str, object]]:
    return [json.loads(line) for p in out_dir.glob("obs.*.jsonl") for line in p.read_text(encoding="utf-8").splitlines()]


def _wait_for(predicate: object, *, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return True
        time.sleep(0.05)
    return False


def test_completed_rows_are_persisted_while_a_slow_tail_is_still_running(tmp_path: Path) -> None:
    """The age-based flush must fire on a timer, not only when the next observation happens to complete."""
    tail = threading.Event()

    def responder(req: WireRequest) -> Reply:
        idx = int(req.json()["messages"][-1]["content"].rsplit(" ", 1)[-1])
        return Reply.json(chat_completion("ok"), gate=tail if idx >= 10 else None)

    with serve(responder) as srv:
        cfg = _study(tmp_path, srv.base_url, n=20, extra="concurrency: 50\n")
        proc = subprocess.Popen(
            [CLI, "collect", "--config", str(cfg)],
            cwd=tmp_path,
            env={**os.environ, "BM_TEST_TOKEN": "tok"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert _wait_for(lambda: len(srv.requests) == 20), "the CLI never sent all 20 requests"
            # Ten cells are done and ten are blocked on the gate; the ten must reach the sink without any new completion.
            persisted = _wait_for(lambda: len(_rows(tmp_path / "out")) == 10, timeout_s=15.0)
            proc.send_signal(signal.SIGKILL)
            proc.wait(timeout=30)
        finally:
            tail.set()
            if proc.poll() is None:
                proc.kill()
    assert persisted, f"only {len(_rows(tmp_path / 'out'))} of 10 completed rows were on disk before SIGKILL"
    assert sorted(r["record_id"] for r in _rows(tmp_path / "out")) == [f"r{i}" for i in range(10)]


def test_python_dash_m_entrypoint() -> None:
    proc = subprocess.run([sys.executable, "-m", "buttermilk", "--help"], capture_output=True, text=True, check=False, cwd=REPO_ROOT)
    assert proc.returncode == 0
    assert "collect" in proc.stdout
