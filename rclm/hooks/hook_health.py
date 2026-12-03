"""Hook run health: did each installed hook actually run, fail, or get killed?

Integrity (integrity.py) proves a hook is *configured*; it cannot see a hook
that crashes, times out, or is skipped by the client. Each handler's main()
wraps its dispatch in track(), which appends one start line and one end line
to an append-only log. A start with no end means the process was killed
before finishing -- in practice a client-side timeout, since every handler
catches its own exceptions.

Lines are single small O_APPEND writes, so concurrent hook processes never
interleave partial records. Check-in summarizes the log (claim_summary) and
deletes the claimed file only after the server accepted it (release_claim).
"""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_DEFAULT_LOG_PATH = Path.home() / ".reclaimllm" / "hook_runs.log"


def _resolve_log_path() -> Path:
    """RCLM_HOOK_RUNS_LOG redirects the log (used by the live E2E suite)."""
    override = os.environ.get("RCLM_HOOK_RUNS_LOG", "").strip()
    return Path(override).expanduser() if override else _DEFAULT_LOG_PATH


_LOG_PATH = _resolve_log_path()
# A start younger than this may still be running; defer it to the next summary.
_UNFINISHED_GRACE_S = 300.0
_MAX_CLAIM_BYTES = 4 * 1024 * 1024


def _append(line: str) -> None:
    with contextlib.suppress(OSError):
        _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(_LOG_PATH, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)


@contextlib.contextmanager
def track(client: str, event: str) -> Iterator[None]:
    """Record one hook invocation. Never raises from its own bookkeeping."""
    run_id = uuid.uuid4().hex[:12]
    _append(f"S\t{client}\t{event}\t{run_id}\t{time.time():.3f}\n")
    try:
        yield
    except BaseException:
        _append(f"E\t{client}\t{event}\t{run_id}\t{time.time():.3f}\terr\n")
        raise
    _append(f"E\t{client}\t{event}\t{run_id}\t{time.time():.3f}\tok\n")


def _claim_path() -> Path:
    return _LOG_PATH.with_name(_LOG_PATH.name + ".claimed")


def claim_summary(now: float | None = None) -> tuple[dict[str, dict[str, Any]], bool]:
    """Move the live log aside and summarize it per client.

    Returns (summary, claimed). A previously claimed file whose upload failed
    is summarized again together with new lines, so counts are not lost.
    Recent unfinished starts are written back to the live log so their end
    line can still pair with them next time.
    """
    now = time.time() if now is None else now
    claim = _claim_path()
    with contextlib.suppress(OSError):
        if _LOG_PATH.exists():
            if claim.exists():
                with _LOG_PATH.open("rb") as src, claim.open("ab") as dst:
                    dst.write(src.read())
                _LOG_PATH.unlink()
            else:
                os.replace(_LOG_PATH, claim)
    if not claim.exists():
        return {}, False

    try:
        if claim.stat().st_size > _MAX_CLAIM_BYTES:
            # Corrupt or runaway log: drop it rather than parse megabytes in a hook.
            claim.unlink()
            return {}, False
        lines = claim.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}, False

    starts: dict[str, tuple[str, str, float]] = {}
    ends: dict[str, tuple[float, str]] = {}
    for line in lines:
        parts = line.split("\t")
        if len(parts) >= 5 and parts[0] == "S":
            with contextlib.suppress(ValueError):
                starts[parts[3]] = (parts[1], parts[2], float(parts[4]))
        elif len(parts) >= 6 and parts[0] == "E":
            with contextlib.suppress(ValueError):
                ends[parts[3]] = (float(parts[4]), parts[5])

    summary: dict[str, dict[str, Any]] = {}
    deferred: list[str] = []
    for run_id, (client, event, started) in starts.items():
        end = ends.get(run_id)
        if end is None and now - started < _UNFINISHED_GRACE_S:
            deferred.append(f"S\t{client}\t{event}\t{run_id}\t{started:.3f}\n")
            continue
        row = summary.setdefault(
            client,
            {
                "runs": 0,
                "errors": 0,
                "unfinished": 0,
                "last_run_at": None,
                "last_error_at": None,
                "last_error_event": None,
            },
        )
        row["runs"] += 1
        if end is None:
            row["unfinished"] += 1
            _mark_error(row, started, event)
            continue
        finished, outcome = end
        if outcome == "ok":
            row["last_run_at"] = max(row["last_run_at"] or 0.0, finished)
        else:
            row["errors"] += 1
            _mark_error(row, finished, event)

    for line in deferred:
        _append(line)
    return {client: _iso_times(row) for client, row in summary.items()}, True


def release_claim() -> None:
    """Delete the claimed log after the server accepted its summary."""
    with contextlib.suppress(OSError):
        _claim_path().unlink()


def _mark_error(row: dict[str, Any], at: float, event: str) -> None:
    if at >= (row["last_error_at"] or 0.0):
        row["last_error_at"] = at
        row["last_error_event"] = event


def _iso_times(row: dict[str, Any]) -> dict[str, Any]:
    from datetime import datetime, timezone

    out = dict(row)
    for key in ("last_run_at", "last_error_at"):
        if out[key] is not None:
            out[key] = (
                datetime.fromtimestamp(out[key], tz=timezone.utc)
                .replace(microsecond=0)
                .isoformat()
                .replace("+00:00", "Z")
            )
    return out
