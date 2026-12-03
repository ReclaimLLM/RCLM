"""Live E2E hook suite: runs real agent CLIs. Opt-in only (RCLM_E2E_LIVE=1); see README.md."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from .clients import CLIENTS
from .harness import BEST_EFFORT_MISSING, ERR, MISSING, OK, UNFINISHED, UNVERIFIED, FakeIngest
from .live import INSTALLED, MATRIX

_HERE = Path(__file__).parent
_ENABLED = os.environ.get("RCLM_E2E_LIVE") == "1"


def pytest_collection_modifyitems(config, items):
    del config
    if _ENABLED:
        return
    skip = pytest.mark.skip(reason="live E2E: set RCLM_E2E_LIVE=1 (runs real CLIs, costs tokens)")
    for item in items:
        path = Path(str(item.fspath))
        if _HERE in path.parents and path.stem.endswith("_live"):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def fake_ingest():
    server = FakeIngest().start()
    yield server
    server.stop()


def _summarize(statuses: list[str]) -> str:
    if not statuses:
        return BEST_EFFORT_MISSING
    for worst in (MISSING, ERR, UNFINISHED, UNVERIFIED):
        if worst in statuses:
            return worst
    return f"{OK} x{len(statuses)}"


def pytest_terminal_summary(terminalreporter):
    if not MATRIX:
        return
    terminalreporter.section("rclm live hook matrix")
    for client, info in sorted(INSTALLED.items()):
        terminalreporter.write_line(
            f"  {client}: rclm {info.version} at {info.location} ({info.log_mode})"
        )
    for client in sorted(MATRIX):
        installed = CLIENTS[client].installed_events
        for event in sorted(installed | set(MATRIX[client])):
            statuses = MATRIX[client].get(event)
            label = _summarize(statuses) if statuses is not None else "not exercised"
            terminalreporter.write_line(f"  {client:<12} {event:<22} {label}")
