# SPDX-License-Identifier: GPL-3.0-or-later
"""The built wheel installs into a clean venv without extras, imports, and runs a collection."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.wire_server import Reply, chat_completion, serve

pytestmark = pytest.mark.packaging
REPO_ROOT = Path(__file__).resolve().parents[1]

_SMOKE = """
import importlib.util, json, sys
import anyio, buttermilk
from buttermilk import LLMEndpoint, GenerationParams, Record
for extra in ("s3fs", "gcsfs", "dlt", "mcp", "opentelemetry.sdk"):
    assert importlib.util.find_spec(extra) is None, f"{extra} must not be installed without its extra"
ep = LLMEndpoint(id="a", model="vendor/a", base_url=sys.argv[1], params=GenerationParams(temperature=0.0, max_tokens=4))
res = anyio.run(lambda: buttermilk.collect(records=[Record(record_id="r", content="hi")], endpoints=[ep], sink=sys.argv[2]))
print(json.dumps({"ok": res.ok_count, "version": buttermilk.__version__}))
"""


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required to build and install the wheel")
def test_wheel_installs_and_runs_in_clean_venv_without_extras(tmp_path: Path) -> None:
    # uv needs the package index; only the collection below must stay offline (conftest routes HTTPS nowhere).
    online = {k: v for k, v in os.environ.items() if k.upper() not in {"HTTPS_PROXY", "NO_PROXY"}}
    dist = tmp_path / "dist"
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(dist)], cwd=REPO_ROOT, check=True, capture_output=True, env=online)
    (wheel,) = dist.glob("buttermilk-*.whl")
    venv = tmp_path / "venv"
    subprocess.run(
        ["uv", "venv", "--python", f"{sys.version_info.major}.{sys.version_info.minor}", str(venv)], check=True, capture_output=True, env=online
    )
    py = venv / "bin" / "python"
    subprocess.run(["uv", "pip", "install", "--python", str(py), str(wheel)], check=True, capture_output=True, env=online)

    cli = subprocess.run([str(venv / "bin" / "buttermilk"), "schema"], capture_output=True, text=True, check=True)
    assert json.loads(cli.stdout)["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    with serve(lambda _: Reply.json(chat_completion("ok"))) as srv:
        out = subprocess.run(
            [str(py), "-c", _SMOKE, srv.base_url, str(tmp_path / "obs.jsonl")], capture_output=True, text=True, check=True, cwd=tmp_path
        )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["ok"] == 1
    assert not list((venv / "lib").glob("python*/site-packages/tests"))
