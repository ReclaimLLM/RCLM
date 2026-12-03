"""Shared plumbing for the live E2E hook suite: fake ingest, CLI runner, hook-run log parsing."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import web

from rclm._endpoints import INGEST_PATH, REDACTION_SETTINGS_PATH

# ---------------------------------------------------------------------------
# Fake ingest server
# ---------------------------------------------------------------------------


class FakeIngest:
    """aiohttp server on a background thread that records every ingest POST."""

    def __init__(self) -> None:
        self._records: list[dict] = []
        self._raw: list[str] = []
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._runner: web.AppRunner | None = None
        self.url = ""

    async def _ingest(self, request: web.Request) -> web.Response:
        body = await request.text()
        with self._lock:
            self._raw.append(body)
            with contextlib.suppress(json.JSONDecodeError):
                self._records.append(json.loads(body))
        return web.json_response({"ok": True})

    @staticmethod
    async def _empty(request: web.Request) -> web.Response:
        """Redaction settings and any other client call: an empty, successful reply."""
        del request
        return web.json_response({})

    async def _start(self) -> None:
        app = web.Application(client_max_size=256 * 1024 * 1024)
        app.router.add_post(INGEST_PATH, self._ingest)
        app.router.add_get(REDACTION_SETTINGS_PATH, self._empty)
        app.router.add_route("*", "/{tail:.*}", self._empty)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"http://127.0.0.1:{port}"

    def start(self) -> FakeIngest:
        ready = threading.Event()

        def _run() -> None:
            asyncio.set_event_loop(self._loop)
            self._loop.run_until_complete(self._start())
            ready.set()
            self._loop.run_forever()

        threading.Thread(target=_run, daemon=True).start()
        if not ready.wait(10):
            raise RuntimeError("fake ingest server did not start")
        return self

    def stop(self) -> None:
        if self._runner is not None:
            asyncio.run_coroutine_threadsafe(self._runner.cleanup(), self._loop).result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)

    def records(self) -> list[dict]:
        with self._lock:
            return list(self._records)

    def raw_payloads(self) -> list[str]:
        with self._lock:
            return list(self._raw)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._raw.clear()


# ---------------------------------------------------------------------------
# Hook-run log (rclm.hooks.hook_health format)
# ---------------------------------------------------------------------------

OK, ERR, UNFINISHED, MISSING, BEST_EFFORT_MISSING, UNVERIFIED = (
    "ok",
    "err",
    "unfinished",
    "missing",
    "not fired",
    "unverified",
)


def parse_hook_runs(paths: list[Path], since: float = 0.0) -> dict[tuple[str, str], list[str]]:
    """Return {(client, event): [ok|err|unfinished, ...]} for runs started at/after `since`.

    Reads several files because check-in may rename the live log to `.claimed` mid-run.
    """
    starts: dict[str, tuple[str, str]] = {}
    ends: dict[str, str] = {}
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            parts = line.split("\t")
            if len(parts) >= 5 and parts[0] == "S":
                with contextlib.suppress(ValueError):
                    if float(parts[4]) >= since:
                        starts[parts[3]] = (parts[1], parts[2])
            elif len(parts) >= 6 and parts[0] == "E":
                ends[parts[3]] = parts[5]
    runs: dict[tuple[str, str], list[str]] = defaultdict(list)
    for run_id, key in starts.items():
        runs[key].append(ends.get(run_id, UNFINISHED))
    return dict(runs)


def wait_for_hooks_settled(paths: list[Path], since: float, timeout: float = 20.0) -> None:
    """Some clients fire SessionEnd/stop hooks as they exit; wait until every start has an end."""
    if not paths:  # no hook-run log to watch: just give exit-time uploads a moment
        time.sleep(5)
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        runs = parse_hook_runs(paths, since)
        if runs and not any(UNFINISHED in v for v in runs.values()):
            return
        time.sleep(0.5)


def event_status(runs: dict[tuple[str, str], list[str]], client: str, event: str) -> str:
    statuses = runs.get((client, event), [])
    if not statuses:
        return MISSING
    if ERR in statuses:
        return ERR
    if UNFINISHED in statuses:
        return UNFINISHED
    return OK


# ---------------------------------------------------------------------------
# Expected events, derived from the installer (single source of truth)
# ---------------------------------------------------------------------------

_HOOK_CMD = re.compile(r"rclm-(\w+)-hooks (\w+)")


def events_in(hooks_to_inject: dict) -> set[str]:
    """Event names referenced by an installer _*_HOOKS_TO_INJECT dict."""
    return {m.group(2) for m in _HOOK_CMD.finditer(json.dumps(hooks_to_inject))}


def _hook_commands(config_path: Path, binary: str) -> list[tuple[str, str]]:
    """(executable, event) for every `<.../binary> <Event>` command in an installed hook config."""
    if not config_path.exists():
        return []
    found: list[tuple[str, str]] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            command = node.get("command")
            if isinstance(command, str):
                with contextlib.suppress(ValueError):
                    tokens = shlex.split(command)
                    for exe, event in zip(tokens, tokens[1:], strict=False):
                        if Path(exe).name == binary:
                            found.append((exe, event))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(config_path.read_text() or "{}"))
    return found


def missing_from_config(config_path: Path, binary: str, events: set[str]) -> set[str]:
    """Events whose `<binary> <Event>` command is absent from an installed hook config."""
    return events - {event for _, event in _hook_commands(config_path, binary)}


def configured_binary(config_path: Path, binary: str) -> Path | None:
    """Hook executable the installed config invokes (the installer writes absolute paths)."""
    for exe, _ in _hook_commands(config_path, binary):
        resolved = exe if os.path.isabs(exe) else shutil.which(exe)
        if resolved:
            return Path(resolved)
    return None


@dataclass(frozen=True)
class InstalledRclm:
    """The rclm build the real CLIs will run, probed through the hook script's interpreter."""

    interpreter: str
    version: str
    location: str
    has_hook_health: bool  # writes ~/.reclaimllm/hook_runs.log
    supports_log_override: bool  # honors RCLM_HOOK_RUNS_LOG

    @property
    def log_mode(self) -> str:
        if self.supports_log_override:
            return "isolated log"
        return (
            "shared ~/.reclaimllm log"
            if self.has_hook_health
            else "no hook log (events unverified)"
        )


_PROBE = """
import importlib, importlib.metadata as m, json, rclm
try:
    h = importlib.import_module("rclm.hooks.hook_health")
except ImportError:
    h = None
print(json.dumps({"version": m.version("rclm"), "location": rclm.__file__,
                  "health": h is not None, "override": hasattr(h, "_resolve_log_path")}))
"""


def probe_installed(hook_executable: Path) -> InstalledRclm:
    first = hook_executable.read_text(errors="replace").splitlines()[0]
    interpreter = first[2:].strip() if first.startswith("#!") else sys.executable
    # -I and a neutral cwd: the hook process must not pick up this checkout from sys.path.
    out = subprocess.run(
        [*shlex.split(interpreter), "-I", "-c", _PROBE],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=Path.home(),
    )
    if out.returncode != 0:
        raise RuntimeError(f"cannot probe rclm via {interpreter}: {out.stderr[-500:]}")
    info = json.loads(out.stdout.strip().splitlines()[-1])
    return InstalledRclm(
        interpreter, info["version"], info["location"], info["health"], info["override"]
    )


# ---------------------------------------------------------------------------
# CLI runner
# ---------------------------------------------------------------------------


@dataclass
class CliRun:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    runs: dict[tuple[str, str], list[str]] = field(default_factory=dict)

    def describe(self) -> str:
        return (
            f"argv={self.argv}\nexit={self.returncode} ({self.duration_s:.1f}s)\n"
            f"stdout(tail)={self.stdout[-1500:]}\nstderr(tail)={self.stderr[-1500:]}"
        )


def run_cli(
    argv: list[str], *, cwd: Path, env: dict[str, str], log_paths: list[Path], timeout: float = 300
) -> CliRun:
    """Run a real agent CLI headless, then collect hook runs started during it."""
    since = time.time()
    started = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = -1
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = f"TIMEOUT after {timeout}s\n" + (
            exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        )
    wait_for_hooks_settled(log_paths, since)
    return CliRun(argv, rc, out, err, time.monotonic() - started, parse_hook_runs(log_paths, since))
