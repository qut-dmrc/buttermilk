# SPDX-License-Identifier: GPL-3.0-or-later
"""In CI each extras job sets BM_REQUIRE_EXTRA=<extra>: its own tests must run and pass, never skip.

Locally the extras tests skip when their optional dependency (or Docker) is missing. In the CI job that exists to
test one extra, a skip would turn a broken install into a green tick, so any skip in that extra's module is
reported as a failure, and the session fails if none of that module's tests passed.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

REQUIRED = os.environ.get("BM_REQUIRE_EXTRA", "").strip()
_MODULE = f"test_{REQUIRED}.py"
_passed: list[str] = []


def _is_required(nodeid: str) -> bool:
    return bool(REQUIRED) and nodeid.split("::", 1)[0].endswith(_MODULE)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]) -> Any:
    outcome = yield
    report = outcome.get_result()
    if not _is_required(item.nodeid):
        return
    if report.skipped:
        report.outcome = "failed"
        report.longrepr = f"BM_REQUIRE_EXTRA={REQUIRED}: this test skipped ({report.longrepr}) but this job exists to run it"
    elif report.when == "call" and report.passed:
        _passed.append(item.nodeid)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Any:
    outcome = yield
    report = outcome.get_result()
    if _is_required(collector.nodeid) and report.skipped:
        report.outcome = "failed"
        report.longrepr = (
            f"BM_REQUIRE_EXTRA={REQUIRED}: {collector.nodeid} was skipped at import ({report.longrepr}); is the [{REQUIRED}] extra installed?"
        )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if REQUIRED and not _passed and exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print(f"\nBM_REQUIRE_EXTRA={REQUIRED}: no test in {_MODULE} passed")
