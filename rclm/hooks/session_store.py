"""Per-session JSONL accumulation in ~/.reclaimllm/sessions/{session_id}.jsonl.

Claude Code runs hooks sequentially per session. Grok CLI can run Stop and
SessionEnd together, so finalization takes an exclusive lock.
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import json
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

_SESSIONS_DIR = Path.home() / ".reclaimllm" / "sessions"
_HOOK_HEALTH_MAX_RECORDS = 100
_ORPHANED_SIDECAR_MAX_AGE_S = 7 * 24 * 60 * 60


def _ensure_private_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)


def _atomic_private_write(destination: Path, contents: str) -> None:
    """Atomically replace a local capture sidecar with owner-only permissions."""
    _ensure_private_dir(destination.parent)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(contents)
        os.replace(temporary, destination)
        os.chmod(destination, 0o600)
    except Exception:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def _session_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.jsonl"


def _dedupe_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.dedupe.json"


def _read_cache_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.readcache.json"


def _mechanism_savings_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.mechanisms.json"


def _image_eviction_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.imageeviction.json"


def _result_delta_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.resultdelta.json"


def _hook_health_dir() -> Path:
    """Return the persistent Claude hook-health directory.

    Deriving this from ``_SESSIONS_DIR`` keeps tests isolated when they redirect
    the session store and keeps health metadata outside normal session cleanup.
    """
    return _SESSIONS_DIR.parent / "hook-health" / "claude"


def _hook_health_path(session_id: str) -> Path:
    return _hook_health_dir() / f"{session_id}.json"


def _marker_path(session_id: str, marker: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.{marker}.marker"


def has_marker(session_id: str, marker: str) -> bool:
    return _marker_path(session_id, marker).exists()


def write_marker(session_id: str, marker: str) -> None:
    _atomic_private_write(_marker_path(session_id, marker), "1")


def read_dedupe_state(session_id: str) -> dict[str, dict]:
    try:
        data = json.loads(_dedupe_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_dedupe_state(session_id: str, state: dict[str, dict]) -> None:
    _atomic_private_write(_dedupe_path(session_id), json.dumps(state))


def read_read_cache_state(session_id: str) -> dict:
    try:
        data = json.loads(_read_cache_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_read_cache_state(session_id: str, state: dict) -> None:
    """Atomically persist range-cache state for one session."""
    _atomic_private_write(_read_cache_path(session_id), json.dumps(state, separators=(",", ":")))


def read_mechanism_savings_state(session_id: str) -> dict:
    try:
        data = json.loads(_mechanism_savings_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_mechanism_savings_state(session_id: str, state: dict) -> None:
    """Atomically persist cumulative mechanism savings for one host session."""
    _atomic_private_write(
        _mechanism_savings_path(session_id), json.dumps(state, separators=(",", ":"))
    )


def read_image_eviction_state(session_id: str) -> dict:
    try:
        data = json.loads(_image_eviction_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_image_eviction_state(session_id: str, state: dict) -> None:
    """Atomically persist image-eviction LRU state for one session."""
    _atomic_private_write(
        _image_eviction_path(session_id), json.dumps(state, separators=(",", ":"))
    )


def read_result_delta_state(session_id: str) -> dict:
    try:
        data = json.loads(_result_delta_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_result_delta_state(session_id: str, state: dict) -> None:
    """Atomically persist bounded differential-result state for one session."""
    _atomic_private_write(_result_delta_path(session_id), json.dumps(state, separators=(",", ":")))


def atomic_private_write(destination: Path, contents: str) -> None:
    """Public owner-only atomic write for hook state kept outside session sidecars."""
    _atomic_private_write(destination, contents)


def _read_cap_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.readcap.json"


def read_read_cap_state(session_id: str) -> dict:
    try:
        data = json.loads(_read_cap_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_read_cap_state(session_id: str, state: dict) -> None:
    """Persist applied Read-cap records for one context window."""
    _atomic_private_write(_read_cap_path(session_id), json.dumps(state, separators=(",", ":")))


def _outline_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.outline.json"


def read_outline_state(session_id: str) -> dict:
    try:
        data = json.loads(_outline_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_outline_state(session_id: str, state: dict) -> None:
    """Persist which files this context has read and which got an outline."""
    _atomic_private_write(_outline_path(session_id), json.dumps(state, separators=(",", ":")))


def _transcript_cursor_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.transcriptcursor.json"


def read_transcript_cursor(session_id: str) -> int:
    """Byte offset of the host transcript already scanned for compaction boundaries."""
    try:
        data = json.loads(_transcript_cursor_path(session_id).read_text(encoding="utf-8"))
        offset = data.get("offset") if isinstance(data, dict) else None
        return offset if isinstance(offset, int) and offset >= 0 else 0
    except (OSError, json.JSONDecodeError):
        return 0


def write_transcript_cursor(session_id: str, offset: int) -> None:
    _atomic_private_write(_transcript_cursor_path(session_id), json.dumps({"offset": offset}))


def reset_context_reference_state(session_id: str) -> None:
    """Forget state whose replacements refer back to earlier model-visible results.

    Read-cache stubs, result deltas and dedupe pointers are only valid while the
    original result is still in the model's context.
    """
    for path in (
        _read_cache_path(session_id),
        _result_delta_path(session_id),
        _dedupe_path(session_id),
        _outline_path(session_id),
        _read_cap_path(session_id),
    ):
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


def _start_brief_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.startbrief.json"


def read_start_brief_state(session_id: str) -> dict:
    try:
        data = json.loads(_start_brief_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_start_brief_state(session_id: str, state: dict) -> None:
    """Atomically persist the last-injected ranked-brief file set, for turn gating."""
    _atomic_private_write(_start_brief_path(session_id), json.dumps(state, separators=(",", ":")))


def _cursor_turn_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.cursorturn.json"


def read_cursor_turn_state(session_id: str) -> dict:
    try:
        data = json.loads(_cursor_turn_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_cursor_turn_state(session_id: str, state: dict) -> None:
    """Atomically persist the prompt captured at Cursor's beforeSubmitPrompt, for
    consumption at the next postToolUse (Cursor's beforeSubmitPrompt cannot inject
    additional_context itself -- see rclm.hooks.cursor_handler). Deliberately a
    separate sidecar from start_brief's own turn-gating state above: this tracks
    "has this turn's prompt been consumed yet", not "what was last injected"."""
    _atomic_private_write(_cursor_turn_path(session_id), json.dumps(state, separators=(",", ":")))


def write_hook_health(session_id: str, record: dict) -> None:
    """Atomically persist one metadata-only hook-health record and bound history."""
    directory = _hook_health_dir()
    destination = _hook_health_path(session_id)
    _ensure_private_dir(directory.parent)
    _atomic_private_write(destination, json.dumps(record, separators=(",", ":")))

    try:
        records = sorted(
            directory.glob("*.json"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
    except OSError:
        return
    for stale in records[_HOOK_HEALTH_MAX_RECORDS:]:
        with contextlib.suppress(OSError):
            stale.unlink()


def read_hook_health(session_id: str) -> dict:
    """Read one hook-health record, returning an empty dict when unavailable."""
    try:
        data = json.loads(_hook_health_path(session_id).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def prune_stale_sidecars(*, max_age_s: int = _ORPHANED_SIDECAR_MAX_AGE_S) -> None:
    """Remove session sidecars abandoned by sessions that never emitted SessionEnd."""
    cutoff = time.time() - max_age_s
    for pattern in (
        "*.dedupe.json",
        "*.readcache.json",
        "*.mechanisms.json",
        "*.imageeviction.json",
        "*.resultdelta.json",
        "*.transcriptcursor.json",
        "*.outline.json",
        "*.readcap.json",
        "*.startbrief.json",
        "*.cursorturn.json",
        "*.marker",
    ):
        for path in _SESSIONS_DIR.glob(pattern):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                continue


def append_event(session_id: str, event: dict) -> None:
    """Append one JSON event dict as a line to the session file."""
    _ensure_private_dir(_SESSIONS_DIR)
    path = _session_path(session_id)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
    os.chmod(path, 0o600)


def read_events(session_id: str) -> list[dict]:
    """Read all JSON event lines for a session. Returns [] if file missing."""
    path = _session_path(session_id)
    if not path.exists():
        return []
    events: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("session_store: malformed JSON line in %s, skipping", path)
    return events


def cleanup_events(session_id: str) -> None:
    """Delete turn-scoped events while preserving session-scoped optimization state."""
    path = _session_path(session_id)
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _finalize_lock_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.finalize.lock"


def _finalized_path(session_id: str) -> Path:
    return _SESSIONS_DIR / f"{session_id}.finalized"


@contextlib.contextmanager
def finalize_lock(session_id: str) -> Iterator[None]:
    """Serialize Stop upload and SessionEnd cleanup for one session."""
    _ensure_private_dir(_SESSIONS_DIR)
    path = _finalize_lock_path(session_id)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def session_finalized(session_id: str) -> bool:
    return _finalized_path(session_id).is_file()


def mark_session_finalized(session_id: str) -> None:
    _ensure_private_dir(_SESSIONS_DIR)
    path = _finalized_path(session_id)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.close(fd)


def clear_session_finalized(session_id: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        _finalized_path(session_id).unlink()


def cleanup(session_id: str) -> None:
    """Delete all local state after the host's final session-end event."""
    cleanup_events(session_id)
    with contextlib.suppress(FileNotFoundError):
        _dedupe_path(session_id).unlink()
    with contextlib.suppress(FileNotFoundError):
        _read_cache_path(session_id).unlink()
    with contextlib.suppress(FileNotFoundError):
        _mechanism_savings_path(session_id).unlink()
    with contextlib.suppress(FileNotFoundError):
        _image_eviction_path(session_id).unlink()
    with contextlib.suppress(FileNotFoundError):
        _result_delta_path(session_id).unlink()
    with contextlib.suppress(FileNotFoundError):
        _transcript_cursor_path(session_id).unlink()
    with contextlib.suppress(FileNotFoundError):
        _outline_path(session_id).unlink()
    with contextlib.suppress(FileNotFoundError):
        _read_cap_path(session_id).unlink()
    # Subagent contexts keep their own reference state (see claude_handler).
    for path in _SESSIONS_DIR.glob(f"{glob.escape(session_id)}.agent-*"):
        with contextlib.suppress(OSError):
            path.unlink()
