# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared boundary-only fixtures for Buttermilk v2.0 tests."""

from __future__ import annotations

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
