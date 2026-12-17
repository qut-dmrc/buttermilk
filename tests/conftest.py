# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared boundary-only fixtures for Buttermilk v2.0 tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Run pytest-anyio async tests on asyncio."""
    return "asyncio"


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point HOME at tmp_path so tests assert zero ~/.cache writes cleanly."""
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


@pytest.fixture(autouse=True, scope="session")
def _no_live_price_refresh() -> Iterator[None]:
    """A live run refreshes genai-prices data over HTTPS; route that (and any other HTTPS) to a closed local port.

    Set in the environment, so it also covers CLI subprocesses: the refresh fails fast and buttermilk falls back to
    the bundled prices. Loopback test servers are plain HTTP and exempt via NO_PROXY.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
        mp.setenv("NO_PROXY", "127.0.0.1,localhost")
        yield
