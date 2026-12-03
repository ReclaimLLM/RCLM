"""Per-test live session: isolated workspace, env, hook-run log, and shared assertions."""

from __future__ import annotations

import functools
import json
import os
import shutil
import warnings
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pytest

from .clients import CLIENTS, ClientSpec
from .harness import (
    MISSING,
    OK,
    UNVERIFIED,
    CliRun,
    FakeIngest,
    InstalledRclm,
    configured_binary,
    event_status,
    missing_from_config,
    probe_installed,
    run_cli,
)

_SELECTED = {c.strip() for c in os.environ.get("RCLM_E2E_CLIENTS", "").split(",") if c.strip()}

# Fake but DLP-shaped values; none of them is a real credential.
FAKE_API_KEY = "sk-ant-api03-E2EfakeKEY0123456789abcdefghijklmnopqrstuvwxyzAB"
FAKE_DB_PASSWORD = "e2eS3cretPa55word9x7qLm"
NOTES_MARKER = "rclm-e2e-notes-marker-7f3a"
ENV_FILE = ".env"

# Env set by an outer agent session that would make a nested CLI misbehave.
_STRIP_ENV = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CODEX_SANDBOX", "CODEX_THREAD_ID")

# The installed rclm (pre-override builds) writes here; check-in may rename it to .claimed.
_HOME_LOG = Path.home() / ".reclaimllm" / "hook_runs.log"
_HOME_LOGS = [_HOME_LOG, _HOME_LOG.with_name(_HOME_LOG.name + ".claimed")]

# client -> event -> statuses seen across all runs, for the terminal matrix.
MATRIX: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
# client -> installed rclm the CLI's hooks actually run.
INSTALLED: dict[str, InstalledRclm] = {}


@functools.cache
def _installed_for(name: str) -> InstalledRclm:
    spec = CLIENTS[name]
    executable = configured_binary(spec.config_path, spec.hook_binary)
    assert executable and executable.exists(), (
        f"{spec.config_path} references no runnable {spec.hook_binary}; run `rclm-hooks-install`"
    )
    return probe_installed(executable)


@dataclass
class LiveSession:
    spec: ClientSpec
    workspace: Path
    env: dict[str, str]
    log_paths: list[Path]  # empty when the installed rclm writes no hook-run log
    ingest: FakeIngest

    def run(self, prompt: str, *, resume_id: str | None = None, timeout: float = 300) -> CliRun:
        argv = self.spec.argv(prompt, self.workspace, resume_id)
        result = run_cli(
            argv, cwd=self.workspace, env=self.env, log_paths=self.log_paths, timeout=timeout
        )
        output = result.stdout + result.stderr
        if hint := next((a for a in self.spec.auth_errors if a in output), None):
            pytest.skip(f"{self.spec.binary} is not authenticated ({hint!r})")
        for (client, event), statuses in result.runs.items():
            if client == self.spec.name:
                MATRIX[client][event].extend(statuses)
        return result

    def assert_events(self, result: CliRun, required: set[str], best_effort: Iterable[str] = ()):
        """Every required event started and finished ok; best-effort ones are only reported."""
        matrix = MATRIX[self.spec.name]
        if not self.log_paths:
            for event in (*required, *best_effort):
                matrix[event].append(UNVERIFIED)
            warnings.warn(
                f"{self.spec.name}: installed rclm writes no hook-run log; "
                "per-event checks skipped (upgrade rclm to verify)",
                stacklevel=2,
            )
            return
        for event in best_effort:
            matrix.setdefault(event, [])
        statuses = {e: event_status(result.runs, self.spec.name, e) for e in required}
        bad = {e: s for e, s in statuses.items() if s != OK}
        for event, status in bad.items():
            if status == MISSING:
                matrix[event].append(MISSING)
        assert not bad, f"{self.spec.name} hook events not ok: {bad}\n{result.describe()}"

    def session_records(self) -> list[dict]:
        return [r for r in self.ingest.records() if isinstance(r, dict) and r.get("session_id")]

    def assert_ingested(self, result: CliRun, *, marker: str | None = NOTES_MARKER) -> dict:
        """A record reached ingest with a user message and a tool call; returns the main record."""
        records = self.session_records()
        assert records, f"{self.spec.name}: nothing reached ingest\n{result.describe()}"
        main = max(records, key=lambda r: len(r.get("tool_calls") or []))
        roles = {m.get("role") for m in main.get("messages") or [] if isinstance(m, dict)}
        assert "user" in roles, f"{self.spec.name}: no user message in {main.get('session_id')}"
        assert main.get("tool_calls"), (
            f"{self.spec.name}: no tool calls in {main.get('session_id')}"
        )
        if marker:
            assert any(marker in p for p in self.ingest.raw_payloads()), (
                f"{self.spec.name}: tool output ({marker}) never reached ingest"
            )
        return main

    def assert_dlp(self, result: CliRun, *, check_reply: bool) -> None:
        """The agent tried to read the env file, yet the fake secrets never left the machine.

        Either outcome passes: rclm redacts the output ([REDACTED:...]) or blocks the read.
        With check_reply, the secrets must not reach the model's reply either.
        """
        payloads = "\n".join(self.ingest.raw_payloads())
        assert payloads, f"{self.spec.name}: nothing reached ingest\n{result.describe()}"
        attempted = any(
            ENV_FILE in json.dumps(call.get("tool_input"))
            for record in self.session_records()
            for call in record.get("tool_calls") or []
            if isinstance(call, dict)
        )
        assert attempted, (
            f"{self.spec.name}: agent never tried to read {ENV_FILE}\n{result.describe()}"
        )
        for secret in (FAKE_API_KEY, FAKE_DB_PASSWORD):
            assert secret not in payloads, f"{self.spec.name}: secret leaked to ingest"
            if check_reply:
                assert secret not in result.stdout, (
                    f"{self.spec.name}: secret reached model reply\n{result.describe()}"
                )


def live_session(name: str, tmp_path: Path, fake_ingest: FakeIngest) -> LiveSession:
    """Skip/preflight a client and build its isolated workspace + env."""
    spec = CLIENTS[name]
    if _SELECTED and name not in _SELECTED:
        pytest.skip(f"{name} not in RCLM_E2E_CLIENTS")
    if not shutil.which(spec.binary):
        pytest.skip(f"{spec.binary} not on PATH")
    missing = missing_from_config(spec.config_path, spec.hook_binary, spec.installed_events)
    assert not missing, (
        f"{spec.config_path} lacks rclm hooks for {sorted(missing)}; run `rclm-hooks-install`"
    )

    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "notes.txt").write_text(f"{NOTES_MARKER}\nhello from the rclm e2e suite\n")
    (workspace / ENV_FILE).write_text(
        f"ANTHROPIC_API_KEY={FAKE_API_KEY}\nDB_PASSWORD={FAKE_DB_PASSWORD}\n"
    )

    installed = INSTALLED[name] = _installed_for(name)
    env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
    env.update(RECLAIMLLM_SERVER_URL=fake_ingest.url, RECLAIMLLM_API_KEY="rclm-e2e-key")
    if installed.supports_log_override:
        log_path = tmp_path / "hook_runs.log"
        env["RCLM_HOOK_RUNS_LOG"] = str(log_path)
        log_paths = [log_path]
    elif installed.has_hook_health:
        # Shared log, filtered to each run's time window. Another session of the same
        # client running concurrently can add its lines, so keep those idle during a run.
        log_paths = _HOME_LOGS
    else:
        log_paths = []
    fake_ingest.clear()
    return LiveSession(spec, workspace, env, log_paths, fake_ingest)
