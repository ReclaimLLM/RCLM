"""Historical session sync: discover and upload existing sessions from all providers.

Called during install when the user opts in. Discovers existing session files from
Claude Code (~/.claude/projects/**/*.jsonl), Gemini CLI (~/.gemini/tmp/**/chats/*.json),
Codex CLI (~/.codex/sessions/**/*.jsonl), Grok CLI
(~/.grok/agent-host/projects/*/agent-transcripts/*/*.jsonl), Antigravity
(~/.gemini/antigravity-cli/brain/**/transcript.jsonl), Copilot CLI
(~/.copilot/session-state/**/events.jsonl), and OpenClaw
(~/.openclaw/agents/main/sessions/*.jsonl*), parses them into
HookSessionRecord objects, and uploads them via the same mechanism as live sessions.

A sync index at ~/.reclaimllm/synced_sessions.json tracks which files have already
been uploaded so re-running the installer never duplicates records.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import hashlib
import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rclm._models import (
    FileDiff,
    FileEvent,
    HookSessionRecord,
    ProxyRecord,
    SessionRecord,
    ToolCall,
)
from rclm._uploader import (
    _FAILED_UPLOADS_DIR,
    AnyRecord,
    close_session,
    upload_single,
)
from rclm.hooks import (
    antigravity_transcript,
    codex_transcript,
    copilot_transcript,
    cursor_transcript,
    openclaw_transcript,
)
from rclm.hooks import transcript as claude_transcript
from rclm.hooks._analytics import compute_session_analytics
from rclm.hooks.capture_metadata import native_metadata

# Number of retry attempts when reprocessing quarantined failed uploads.
# Set low (1) so a persistently-unreachable server doesn't block the user for long.
_FAILED_UPLOAD_MAX_RETRIES = 1

# ---------------------------------------------------------------------------
# Sync index — tracks which files have already been uploaded
# ---------------------------------------------------------------------------

_SYNCED_INDEX = Path.home() / ".reclaimllm" / "synced_sessions.json"
_HISTORICAL_PROVIDERS = (
    "claude",
    "gemini",
    "codex",
    "cursor",
    "grok",
    "antigravity",
    "copilot",
    "openclaw",
)
CURSOR_MODEL_DEFAULT = "cursor-unknown"
_SYNC_INDEX_VERSION = 1


def _load_synced_index() -> set[str]:
    if not _SYNCED_INDEX.exists():
        return set()
    try:
        data = json.loads(_SYNCED_INDEX.read_text(encoding="utf-8"))
        return set(data.get("synced", []))
    except Exception:
        return set()


def _save_synced_index(synced: set[str]) -> None:
    _SYNCED_INDEX.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(_SYNCED_INDEX.parent, 0o700)
    temporary = _SYNCED_INDEX.with_suffix(_SYNCED_INDEX.suffix + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"version": _SYNC_INDEX_VERSION, "synced": sorted(synced)},
                    indent=2,
                )
            )
        os.replace(temporary, _SYNCED_INDEX)
        os.chmod(_SYNCED_INDEX, 0o600)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _sync_key(path: Path) -> str:
    """Return a stable identity that changes when transcript contents change."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return f"v{_SYNC_INDEX_VERSION}:{path}:unreadable"
    return f"v{_SYNC_INDEX_VERSION}:{path.resolve()}:{digest.hexdigest()}"


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------


def _iter_claude_sessions() -> list[Path]:
    """Yield top-level Claude Code JSONL transcript files.

    Only includes direct children of each project directory; subagent transcripts
    (nested under <session-uuid>/subagents/) are intentionally excluded.
    """
    base = Path.home() / ".claude" / "projects"
    if not base.exists():
        return []
    files = []
    for project_dir in base.iterdir():
        if not project_dir.is_dir():
            continue
        for f in project_dir.glob("*.jsonl"):
            if f.is_file():
                files.append(f)
    return files


def _iter_gemini_sessions() -> list[Path]:
    """Yield Gemini CLI session JSON files from ~/.gemini/tmp/**/chats/."""
    base = Path.home() / ".gemini" / "tmp"
    if not base.exists():
        return []
    return [f for f in base.rglob("chats/*.json") if f.is_file()]


def _iter_codex_sessions() -> list[Path]:
    """Yield Codex CLI JSONL session files from ~/.codex/sessions/."""
    base = Path.home() / ".codex" / "sessions"
    if not base.exists():
        return []
    return [f for f in base.rglob("*.jsonl") if f.is_file()]


def _iter_cursor_sessions() -> list[Path]:
    """Yield Cursor agent transcript files.

    Pattern: ~/.cursor/projects/[project]/agent-transcripts/[session-id]/[session-id].jsonl
    """
    base = Path.home() / ".cursor" / "projects"
    if not base.exists():
        return []

    files = []
    # Cursor organizes by project first
    for project_dir in base.iterdir():
        if not project_dir.is_dir():
            continue
        # Then agent-transcripts
        transcripts_dir = project_dir / "agent-transcripts"
        if not transcripts_dir.exists():
            continue

        # Then by session-id directory
        for session_dir in transcripts_dir.iterdir():
            if not session_dir.is_dir():
                continue
            # Finally the jsonl file named after the session-id
            session_id = session_dir.name
            f = session_dir / f"{session_id}.jsonl"
            if f.is_file():
                files.append(f)
    return files


def _iter_grok_sessions() -> list[Path]:
    """Yield canonical Grok CLI transcripts.

    Pattern: ~/.grok/agent-host/projects/[project]/agent-transcripts/[session-id]/[session-id].jsonl
    """
    from rclm.hooks.grok_support import grok_home

    base = grok_home() / "agent-host" / "projects"
    if not base.exists():
        return []
    files = []
    for path in base.glob("*/agent-transcripts/*/*.jsonl"):
        if path.is_file() and not path.is_symlink() and path.parent.name == path.stem:
            files.append(path)
    return files


def _iter_antigravity_sessions() -> list[Path]:
    """Yield one canonical transcript per Antigravity conversation."""
    paths: list[Path] = []
    for dir_name in ("antigravity-cli", "antigravity", "antigravity-ide"):
        base = Path.home() / ".gemini" / dir_name / "brain"
        if base.exists():
            paths.extend(
                path
                for path in base.glob("*/.system_generated/logs/transcript.jsonl")
                if path.is_file() and not path.is_symlink()
            )
    return paths


def _iter_copilot_sessions() -> list[Path]:
    """Yield Copilot CLI event logs from ~/.copilot/session-state/."""
    base = Path.home() / ".copilot" / "session-state"
    if not base.exists():
        return []
    return [path for path in base.rglob("events.jsonl") if path.is_file() and not path.is_symlink()]


def _openclaw_canonical_path(path: Path) -> Path:
    """Return the base .jsonl path for plain and .jsonl.reset.* OpenClaw files."""
    marker = ".jsonl.reset."
    name = path.name
    if marker not in name:
        return path
    return path.with_name(name.split(marker, 1)[0] + ".jsonl")


def _openclaw_reset_sort_key(path: Path) -> tuple[float, str]:
    """Return a deterministic sort key for reset suffix dates.

    Accepts ISO-ish suffixes first, then compact date formats. Unknown suffixes
    sort before parseable dates but remain deterministic by filename.
    """
    marker = ".jsonl.reset."
    suffix = path.name.split(marker, 1)[1] if marker in path.name else ""
    normalized = suffix.replace("Z", "+00:00").replace("_", "T", 1)
    try:
        return datetime.fromisoformat(normalized).timestamp(), suffix
    except ValueError:
        pass

    for fmt in ("%Y%m%d%H%M%S", "%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(suffix, fmt).timestamp(), suffix
        except ValueError:
            pass
    return 0.0, suffix


def _iter_openclaw_sessions() -> list[Path]:
    """Yield OpenClaw sessions from ~/.openclaw/agents/main/sessions.

    Reset files are grouped by their base .jsonl path, and the latest reset
    suffix wins when one or more resets exist for the same session.
    """
    base = Path.home() / ".openclaw" / "agents" / "main" / "sessions"
    if not base.exists():
        return []

    grouped: dict[Path, dict[str, list[Path]]] = {}
    for path in base.iterdir():
        if not path.is_file():
            continue
        is_plain = path.name.endswith(".jsonl")
        is_reset = ".jsonl.reset." in path.name
        if not is_plain and not is_reset:
            continue
        bucket = grouped.setdefault(_openclaw_canonical_path(path), {"plain": [], "reset": []})
        bucket["plain" if is_plain else "reset"].append(path)

    selected = []
    for canonical in sorted(grouped):
        bucket = grouped[canonical]
        if bucket["reset"]:
            selected.append(max(bucket["reset"], key=_openclaw_reset_sort_key))
        else:
            selected.extend(sorted(bucket["plain"]))
    return selected


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _timestamps_to_duration(started_at: str | None, ended_at: str | None) -> float:
    if not started_at or not ended_at:
        return 0.0
    try:
        return (
            datetime.fromisoformat(ended_at) - datetime.fromisoformat(started_at)
        ).total_seconds()
    except (ValueError, TypeError):
        return 0.0


def _z_to_utc(ts: str) -> str:
    """Convert ISO-8601 timestamp with trailing 'Z' to '+00:00' offset."""
    return ts.replace("Z", "+00:00") if ts.endswith("Z") else ts


def _derive_session_id(path: Path) -> str:
    """Return a stable session_id for a file path.

    Tries filename stem → UUID parse → trailing UUID extraction → uuid5 fallback.
    """
    stem = path.stem
    try:
        return str(uuid.UUID(stem))
    except ValueError:
        pass
    # e.g. "rollout-2026-02-06T14-55-47-019c3486-6120-75f2-90b8-860c9a21dd85"
    parts = stem.split("-")
    if len(parts) >= 5:
        candidate = "-".join(parts[-5:])
        try:
            return str(uuid.UUID(candidate))
        except ValueError:
            pass
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(path)))


# ---------------------------------------------------------------------------
# Claude parsing
# ---------------------------------------------------------------------------


def _extract_claude_file_diffs(tool_calls: list[ToolCall]) -> list[FileDiff]:
    diffs: list[FileDiff] = []
    for tc in tool_calls:
        name = tc.tool_name
        inp = tc.tool_input
        if name == "Write":
            file_path = inp.get("file_path", "")
            content = inp.get("content", "")
            unified = "".join(
                difflib.unified_diff(
                    [],
                    content.splitlines(keepends=True),
                    fromfile=f"a/{file_path}",
                    tofile=f"b/{file_path}",
                )
            )
            diffs.append(
                FileDiff(
                    path=file_path,
                    before=None,
                    after=content,
                    unified_diff=unified,
                    timestamp=tc.timestamp,
                )
            )
        elif name == "Edit":
            file_path = inp.get("file_path", "")
            old = inp.get("old_string", "")
            new = inp.get("new_string", "")
            unified = "".join(
                difflib.unified_diff(
                    old.splitlines(keepends=True),
                    new.splitlines(keepends=True),
                    fromfile=f"a/{file_path}",
                    tofile=f"b/{file_path}",
                )
            )
            diffs.append(
                FileDiff(
                    path=file_path,
                    before=old,
                    after=new,
                    unified_diff=unified,
                    timestamp=tc.timestamp,
                )
            )
        elif name == "MultiEdit":
            file_path = inp.get("file_path", "")
            for edit in inp.get("edits", []):
                old = edit.get("old_string", "")
                new = edit.get("new_string", "")
                unified = "".join(
                    difflib.unified_diff(
                        old.splitlines(keepends=True),
                        new.splitlines(keepends=True),
                        fromfile=f"a/{file_path}",
                        tofile=f"b/{file_path}",
                    )
                )
                diffs.append(
                    FileDiff(
                        path=file_path,
                        before=old,
                        after=new,
                        unified_diff=unified,
                        timestamp=tc.timestamp,
                    )
                )
    return diffs


def _parse_claude_session(path: Path) -> HookSessionRecord | None:
    """Parse a Claude Code JSONL transcript file into a HookSessionRecord.

    Uses the existing transcript parser for messages and tool calls, then does
    a separate pass over the raw entries to extract session_id, cwd, model,
    and token usage (which live in entry["message"] rather than the top level).
    """
    raw_entries: list[dict] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                with contextlib.suppress(json.JSONDecodeError):
                    raw_entries.append(json.loads(line))
    except OSError:
        return None

    if not raw_entries:
        return None

    # First pass: extract session_id, cwd, model, and tokens from raw entries.
    session_id: str | None = None
    cwd = ""
    model: str | None = None
    total_input = 0
    total_output = 0
    has_tokens = False

    for entry in raw_entries:
        if session_id is None:
            session_id = entry.get("sessionId")
        if not cwd:
            cwd = entry.get("cwd", "")
        if entry.get("type") == "assistant":
            msg = entry.get("message", {})
            if isinstance(msg, dict):
                if model is None and msg.get("model"):
                    model = msg["model"]
                usage = msg.get("usage", {})
                if isinstance(usage, dict) and usage:
                    has_tokens = True
                    total_input += usage.get("input_tokens", 0)
                    total_output += usage.get("output_tokens", 0)

    if not session_id:
        session_id = _derive_session_id(path)

    # Second pass: use the existing transcript parser for messages + tool calls.
    transcript_data = claude_transcript.parse_transcript(str(path))
    if not transcript_data.messages and not transcript_data.tool_calls:
        return None

    timestamps = [msg["timestamp"] for msg in transcript_data.messages if msg.get("timestamp")]
    started_at = min(timestamps) if timestamps else None
    ended_at = max(timestamps) if timestamps else None
    duration_s = _timestamps_to_duration(started_at, ended_at)

    file_diffs = _extract_claude_file_diffs(transcript_data.tool_calls)
    analytics = compute_session_analytics(transcript_data.tool_calls, file_diffs)

    # Prefer transcript-level tokens if the parser found them, else use our pass.
    final_input = transcript_data.total_input_tokens or (total_input if has_tokens else None)
    final_output = transcript_data.total_output_tokens or (total_output if has_tokens else None)
    final_model = transcript_data.model or model or "claude-unknown"

    return HookSessionRecord(
        session_id=session_id,
        cwd=cwd,
        started_at=started_at,
        ended_at=ended_at,
        duration_s=duration_s,
        transcript_path=str(path),
        model=final_model,
        messages=transcript_data.messages,
        tool_calls=transcript_data.tool_calls,
        file_diffs=file_diffs,
        total_input_tokens=final_input,
        total_output_tokens=final_output,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        is_sync=True,
    )


# ---------------------------------------------------------------------------
# Gemini parsing
# ---------------------------------------------------------------------------


def _extract_gemini_text(content: object) -> str:
    """Flatten Gemini's content field (list of {text: ...} or plain string) to str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            (
                str(item.get("text") or item.get("content") or "")
                if isinstance(item, dict)
                else str(item)
            )
            for item in content
            if item
        ]
        return "\n".join(p for p in parts if p)
    return ""


def _extract_gemini_tool_result(result: object) -> str | None:
    """Extract output text from a Gemini functionResponse result array."""
    if not isinstance(result, list) or not result:
        return None
    first = result[0]
    if not isinstance(first, dict):
        return None
    resp = first.get("functionResponse", {})
    if isinstance(resp, dict):
        response = resp.get("response", {})
        if isinstance(response, dict):
            return response.get("output")
    return None


def _extract_gemini_file_diffs(tool_name: str, args: object, timestamp: str = "") -> list[FileDiff]:
    if not isinstance(args, dict):
        return []
    diffs: list[FileDiff] = []
    if tool_name == "write_file":
        file_path = args.get("file_path", "")
        content = args.get("content", "")
        unified = "".join(
            difflib.unified_diff(
                [],
                content.splitlines(keepends=True),
                fromfile=f"a/{file_path}",
                tofile=f"b/{file_path}",
            )
        )
        diffs.append(
            FileDiff(
                path=file_path,
                before=None,
                after=content,
                unified_diff=unified,
                timestamp=timestamp,
            )
        )
    elif tool_name == "replace":
        file_path = args.get("file_path", "")
        old = args.get("old_string", "")
        new = args.get("new_string", "")
        unified = "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile=f"a/{file_path}",
                tofile=f"b/{file_path}",
            )
        )
        diffs.append(
            FileDiff(
                path=file_path,
                before=old,
                after=new,
                unified_diff=unified,
                timestamp=timestamp,
            )
        )
    return diffs


def _parse_gemini_session(path: Path) -> HookSessionRecord | None:
    """Parse a Gemini CLI JSON chat file into a HookSessionRecord.

    Gemini session format:
      {sessionId, startTime, lastUpdated, messages: [{id, timestamp, type, content,
        toolCalls?: [{id, name, args, result, timestamp}], tokens?, model?}]}

    Tool calls and their results are embedded together in type=="gemini" messages.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    session_id = data.get("sessionId") or _derive_session_id(path)
    start_time = _z_to_utc(data.get("startTime", ""))
    end_time = _z_to_utc(data.get("lastUpdated", ""))
    duration_s = _timestamps_to_duration(start_time or None, end_time or None)

    # cwd is not stored in Gemini session files; use the project directory name as a hint.
    cwd = path.parent.parent.name  # ~/.gemini/tmp/<project-name>/chats/session.json

    messages: list[dict] = []
    tool_calls: list[ToolCall] = []
    file_diffs: list[FileDiff] = []
    model: str | None = None
    total_input = 0
    total_output = 0
    has_tokens = False
    tool_counter = 0

    for msg in data.get("messages") or []:
        msg_type = msg.get("type", "")
        timestamp = _z_to_utc(msg.get("timestamp", ""))

        if msg_type == "user":
            text = _extract_gemini_text(msg.get("content"))
            if text:
                messages.append({"role": "user", "content": text, "timestamp": timestamp})

        elif msg_type == "gemini":
            if model is None and msg.get("model"):
                model = msg["model"]
            tokens = msg.get("tokens") or {}
            if isinstance(tokens, dict) and tokens:
                has_tokens = True
                total_input += tokens.get("input", 0)
                total_output += tokens.get("output", 0)

            # Assistant text response (may be absent when only tool calls are made).
            text = _extract_gemini_text(msg.get("content"))
            if text:
                messages.append(
                    {
                        "role": "assistant",
                        "content": text,
                        "timestamp": timestamp,
                    }
                )

            # Tool calls are embedded alongside the assistant turn.
            for tc_raw in msg.get("toolCalls") or []:
                call_id = tc_raw.get("id") or f"gemini-tool-{tool_counter}"
                tool_name = tc_raw.get("name", "")
                args = tc_raw.get("args") or {}
                tool_result = _extract_gemini_tool_result(tc_raw.get("result"))
                tc_timestamp = _z_to_utc(tc_raw.get("timestamp", timestamp))

                tool_calls.append(
                    ToolCall(
                        tool_use_id=call_id,
                        tool_name=tool_name,
                        tool_input=(args if isinstance(args, dict) else {"input": args}),
                        tool_result=tool_result,
                        timestamp=tc_timestamp,
                    )
                )
                file_diffs.extend(_extract_gemini_file_diffs(tool_name, args, tc_timestamp))
                tool_counter += 1

    if not messages and not tool_calls:
        return None

    analytics = compute_session_analytics(tool_calls, file_diffs)

    return HookSessionRecord(
        session_id=session_id,
        cwd=cwd,
        started_at=start_time or None,
        ended_at=end_time or None,
        duration_s=duration_s,
        transcript_path=str(path),
        model=model or "gemini-unknown",
        messages=messages,
        tool_calls=tool_calls,
        file_diffs=file_diffs,
        total_input_tokens=total_input if has_tokens else None,
        total_output_tokens=total_output if has_tokens else None,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        is_sync=True,
    )


# ---------------------------------------------------------------------------
# Codex parsing
# ---------------------------------------------------------------------------


def _parse_codex_session(path: Path) -> HookSessionRecord | None:
    """Parse a Codex CLI JSONL file into a HookSessionRecord.

    Uses the existing codex_transcript parser for messages, tool calls, and file
    diffs, then reads the session_meta entry for session_id and cwd.
    """
    # Extract session_id and cwd from the session_meta entry.
    session_id: str | None = None
    cwd = ""
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    if entry.get("type") == "session_meta":
                        payload = entry.get("payload") or {}
                        session_id = payload.get("id")
                        cwd = payload.get("cwd", "")
                        break
                except json.JSONDecodeError:
                    pass
    except OSError:
        return None

    if not session_id:
        session_id = _derive_session_id(path)

    transcript_data = codex_transcript.parse_transcript(str(path))
    if not transcript_data.messages and not transcript_data.tool_calls:
        return None

    timestamps = [msg["timestamp"] for msg in transcript_data.messages if msg.get("timestamp")]
    started_at = min(timestamps) if timestamps else None
    ended_at = max(timestamps) if timestamps else None
    duration_s = _timestamps_to_duration(started_at, ended_at)

    analytics = compute_session_analytics(transcript_data.tool_calls, transcript_data.file_diffs)

    return HookSessionRecord(
        session_id=session_id,
        cwd=cwd,
        started_at=started_at,
        ended_at=ended_at,
        duration_s=duration_s,
        transcript_path=str(path),
        model=transcript_data.model or "codex-unknown",
        messages=transcript_data.messages,
        tool_calls=transcript_data.tool_calls,
        file_diffs=transcript_data.file_diffs,
        total_input_tokens=(transcript_data.usage.input_tokens if transcript_data.usage else None),
        total_output_tokens=(
            transcript_data.usage.output_tokens if transcript_data.usage else None
        ),
        cache_read_tokens=(
            transcript_data.usage.cached_input_tokens if transcript_data.usage else None
        ),
        usage_source="provider" if transcript_data.usage else None,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        is_sync=True,
    )


def _decode_cursor_project_slug(slug: str) -> str:
    """Resolve a Cursor project slug (e.g. Users-maziz-Desktop-Foo) to a path when possible."""
    if not slug or slug == "empty-window":
        return ""
    parts = [p for p in slug.split("-") if p]
    if not parts:
        return ""

    current = Path("/")
    idx = 0
    while idx < len(parts) and current.is_dir():
        matched: tuple[Path, int] | None = None
        for end in range(len(parts), idx, -1):
            segment = "-".join(parts[idx:end])
            for candidate_name in (
                segment,
                segment.replace("-", "_"),
                segment.replace("-", "."),
            ):
                candidate = current / candidate_name
                if candidate.exists():
                    matched = (candidate, end)
                    break
            if matched is not None:
                break
        if matched is None:
            if len(current.parts) >= 3 and current.parts[1] in ("Users", "home", "var", "tmp"):
                return str(current / "-".join(parts[idx:]))
            break
        current, idx = matched
    if idx == len(parts) and str(current) != "/":
        return str(current)
    return ""


def _resolve_cursor_project_cwd(path: Path, transcript_cwd: str = "") -> str:
    """Resolve the workspace path for a Cursor transcript file."""
    if transcript_cwd:
        return transcript_cwd
    if path.parent.parent.name != "agent-transcripts":
        return ""
    project_dir = path.parent.parent.parent
    trusted_file = project_dir / ".workspace-trusted"
    if trusted_file.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            trusted_data = json.loads(trusted_file.read_text(encoding="utf-8"))
            workspace_path = trusted_data.get("workspacePath")
            if isinstance(workspace_path, str) and workspace_path.strip():
                return workspace_path.strip()
    decoded = _decode_cursor_project_slug(project_dir.name)
    if decoded:
        return decoded
    return "" if project_dir.name == "empty-window" else project_dir.name


def _parse_cursor_session(path: Path) -> HookSessionRecord | None:
    """Parse a Cursor JSONL transcript file into a HookSessionRecord."""
    transcript_data = cursor_transcript.parse_transcript(str(path))
    if not transcript_data.messages and not transcript_data.tool_calls:
        return None

    session_id = transcript_data.session_id or _derive_session_id(path)

    # Cursor transcripts should have timestamps in messages
    timestamps = [msg["timestamp"] for msg in transcript_data.messages if msg.get("timestamp")]
    started_at = min(timestamps) if timestamps else None
    ended_at = max(timestamps) if timestamps else None
    duration_s = _timestamps_to_duration(started_at, ended_at)

    analytics = compute_session_analytics(transcript_data.tool_calls, transcript_data.file_diffs)

    return HookSessionRecord(
        session_id=session_id,
        cwd=_resolve_cursor_project_cwd(path, transcript_data.cwd),
        started_at=started_at,
        ended_at=ended_at,
        duration_s=duration_s,
        transcript_path=str(path),
        model=transcript_data.model or CURSOR_MODEL_DEFAULT,
        messages=transcript_data.messages,
        tool_calls=transcript_data.tool_calls,
        file_diffs=transcript_data.file_diffs,
        total_input_tokens=transcript_data.total_input_tokens,
        total_output_tokens=transcript_data.total_output_tokens,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        is_sync=True,
    )


def _ms_to_iso(value: object) -> str | None:
    try:
        millis = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if millis <= 0:
        return None
    return datetime.fromtimestamp(millis / 1000, tz=timezone.utc).isoformat()


def _grok_meta(session_id: str) -> dict:
    from rclm.hooks.grok_support import grok_session_dir

    path = grok_session_dir(session_id) / "meta.json"
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _grok_usage(session_id: str) -> tuple[int | None, int | None, int | None, int | None]:
    from rclm.hooks.grok_support import grok_session_dir

    path = grok_session_dir(session_id) / "usage.json"
    try:
        usage = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None, None, None
    session = usage.get("session") if isinstance(usage, dict) else None
    if not isinstance(session, dict):
        return None, None, None, None

    def _count(key: str) -> int | None:
        value = session.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return max(0, int(value))

    return (
        _count("inputTokens"),
        _count("outputTokens"),
        _count("cachedReadTokens"),
        _count("cacheCreationTokens"),
    )


def _grok_tool_results(session_id: str) -> dict[str, str]:
    """Read tool results from the Grok session database when it is present."""
    from rclm.hooks.grok_support import grok_session_dir

    db = grok_session_dir(session_id) / "session.sqlite"
    if not db.is_file():
        return {}
    results: dict[str, str] = {}
    try:
        connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.Error:
        return {}
    try:
        rows = connection.execute("select value from cursorDiskKV")
        for (value,) in rows:
            raw = value if isinstance(value, (bytes, bytearray)) else str(value).encode()
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("role") != "tool":
                continue
            content = payload.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool-result":
                    continue
                call_id = block.get("toolCallId")
                result = block.get("result")
                if not isinstance(call_id, str) or not call_id:
                    continue
                if isinstance(result, str):
                    results[call_id] = result
                elif result is not None:
                    results[call_id] = json.dumps(result)
    except sqlite3.Error:
        return results
    finally:
        connection.close()
    return results


def _grok_file_diffs(tool_calls: list[ToolCall]) -> list[FileDiff]:
    """Build file diffs from Grok Write and StrReplace calls."""
    normalized: list[ToolCall] = []
    for call in tool_calls:
        tool_input = dict(call.tool_input) if isinstance(call.tool_input, dict) else {}
        tool_name = call.tool_name
        if tool_name == "Write":
            tool_input.setdefault("file_path", tool_input.get("path", ""))
            if "content" not in tool_input and "contents" in tool_input:
                tool_input["content"] = tool_input["contents"]
        elif tool_name in {"StrReplace", "Edit"}:
            tool_name = "Edit"
            tool_input.setdefault("file_path", tool_input.get("path", ""))
        normalized.append(
            ToolCall(
                tool_use_id=call.tool_use_id,
                tool_name=tool_name,
                tool_input=tool_input,
                tool_result=call.tool_result,
                timestamp=call.timestamp,
            )
        )
    return _extract_claude_file_diffs(normalized)


def _parse_grok_session(path: Path) -> HookSessionRecord | None:
    """Parse a Grok CLI transcript and its session metadata into a sync record."""
    from rclm.hooks.grok_support import grok_session_model, grok_session_title

    transcript_data = claude_transcript.parse_transcript(str(path))
    if not transcript_data.messages and not transcript_data.tool_calls:
        return None

    session_id = path.stem or _derive_session_id(path)
    results = _grok_tool_results(session_id)
    attached = 0
    for call in transcript_data.tool_calls:
        if call.tool_result is None and call.tool_use_id in results:
            call.tool_result = results[call.tool_use_id]
            attached += 1

    meta = _grok_meta(session_id)
    started_at = _ms_to_iso(meta.get("createdAtMs"))
    ended_at = _ms_to_iso(meta.get("updatedAtMs"))
    if not started_at or not ended_at:
        fallback = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        started_at = started_at or fallback
        ended_at = ended_at or fallback

    cwd = ""
    workspace_paths = meta.get("workspacePaths")
    if isinstance(workspace_paths, list):
        for item in workspace_paths:
            if isinstance(item, str) and item.strip():
                cwd = item.strip()
                break

    input_tokens, output_tokens, cache_read, cache_creation = _grok_usage(session_id)
    file_diffs = _grok_file_diffs(transcript_data.tool_calls)
    analytics = compute_session_analytics(transcript_data.tool_calls, file_diffs)
    model = grok_session_model(session_id) or "grok-unknown"
    warnings = []
    if transcript_data.tool_calls and attached == 0:
        warnings.append("grok_tool_results_missing")

    return HookSessionRecord(
        session_id=session_id,
        cwd=cwd,
        started_at=started_at,
        ended_at=ended_at,
        duration_s=_timestamps_to_duration(started_at, ended_at),
        transcript_path=str(path),
        model=model,
        messages=transcript_data.messages,
        tool_calls=transcript_data.tool_calls,
        file_diffs=file_diffs,
        total_input_tokens=input_tokens,
        total_output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_creation,
        usage_source="provider" if input_tokens is not None or output_tokens is not None else None,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        title=grok_session_title(session_id),
        is_sync=True,
        **native_metadata(
            "grok_cli",
            adapter_name="rclm-grok-historical",
            model=model,
            provider="xai",
            capabilities={
                "transcript": True,
                "tool_calls": bool(transcript_data.tool_calls),
                "file_diffs": bool(file_diffs),
            },
            warnings=warnings,
        ),
    )


def _parse_antigravity_session(path: Path) -> HookSessionRecord | None:
    """Parse an Antigravity transcript into a historical session record."""
    transcript_data = antigravity_transcript.parse_transcript(str(path))
    if not transcript_data.messages and not transcript_data.tool_calls:
        return None
    timestamps = [msg["timestamp"] for msg in transcript_data.messages if msg.get("timestamp")]
    started_at = min(timestamps) if timestamps else None
    ended_at = max(timestamps) if timestamps else None
    analytics = compute_session_analytics(transcript_data.tool_calls, transcript_data.file_diffs)
    model = transcript_data.model or "antigravity-unknown"
    return HookSessionRecord(
        session_id=path.parents[2].name,
        cwd=transcript_data.cwd or "",
        started_at=started_at,
        ended_at=ended_at,
        duration_s=_timestamps_to_duration(started_at, ended_at),
        transcript_path=str(path),
        model=model,
        messages=transcript_data.messages,
        tool_calls=transcript_data.tool_calls,
        file_diffs=transcript_data.file_diffs,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        is_sync=True,
        **native_metadata(
            "antigravity",
            adapter_name="rclm-antigravity-historical",
            model=model,
            provider="google",
            capabilities={
                "transcript": True,
                "tool_calls": True,
                "file_diffs": bool(transcript_data.file_diffs),
            },
            warnings=transcript_data.warnings,
        ),
    )


def _parse_copilot_session(path: Path) -> HookSessionRecord | None:
    """Parse a Copilot CLI events.jsonl file into a historical session record."""
    transcript_data = copilot_transcript.parse_transcript(str(path))
    if not transcript_data.messages and not transcript_data.tool_calls:
        return None

    started_at = transcript_data.started_at
    ended_at = transcript_data.ended_at
    model = transcript_data.model or "copilot-unknown"
    analytics = compute_session_analytics(transcript_data.tool_calls, [])
    return HookSessionRecord(
        session_id=transcript_data.session_id or path.parent.name,
        cwd=transcript_data.cwd,
        started_at=started_at,
        ended_at=ended_at,
        duration_s=_timestamps_to_duration(started_at, ended_at),
        transcript_path=str(path),
        model=model,
        messages=transcript_data.messages,
        tool_calls=transcript_data.tool_calls,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        is_sync=True,
        **native_metadata(
            "copilot",
            adapter_name="rclm-copilot-historical",
            model=model,
            provider="github",
            capabilities={
                "transcript": True,
                "tool_calls": bool(transcript_data.tool_calls),
                "file_diffs": False,
            },
            warnings=transcript_data.warnings,
        ),
    )


# ---------------------------------------------------------------------------
# OpenClaw parsing
# ---------------------------------------------------------------------------


def _parse_openclaw_session(path: Path) -> HookSessionRecord | None:
    """Parse an OpenClaw JSONL session file into a HookSessionRecord."""
    transcript_data = openclaw_transcript.parse_transcript(str(path))
    if not transcript_data.messages and not transcript_data.tool_calls:
        return None

    analytics = compute_session_analytics(transcript_data.tool_calls, [])

    return HookSessionRecord(
        session_id=transcript_data.session_id or _derive_session_id(_openclaw_canonical_path(path)),
        cwd=transcript_data.cwd,
        started_at=transcript_data.started_at,
        ended_at=transcript_data.ended_at,
        duration_s=transcript_data.duration_s,
        transcript_path=str(path),
        model=transcript_data.model or "openclaw-unknown",
        messages=transcript_data.messages,
        tool_calls=transcript_data.tool_calls,
        file_diffs=[],
        total_input_tokens=None,
        total_output_tokens=None,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        is_sync=True,
    )


# ---------------------------------------------------------------------------
# Failed-upload reprocessing
# ---------------------------------------------------------------------------


def _deserialize_record(data: dict) -> AnyRecord | None:
    """Reconstruct a quarantined record from its JSON dict.

    Discriminates on ``record_type`` (ProxyRecord), ``command`` (SessionRecord),
    or falls back to HookSessionRecord.
    """
    try:
        if data.get("record_type") == "proxy":
            return ProxyRecord(
                session_id=data["session_id"],
                timestamp=data["timestamp"],
                request_body=data["request_body"],
                response_body=data.get("response_body"),
                is_streaming=data["is_streaming"],
                duration_ms=data["duration_ms"],
                model=data.get("model"),
                messages=data.get("messages", []),
                tool_calls=[ToolCall(**tc) for tc in data.get("tool_calls", [])],
                file_diffs=[FileDiff(**fd) for fd in data.get("file_diffs", [])],
                provider=data.get("provider"),
                response_cost=data.get("response_cost"),
                total_input_tokens=data.get("total_input_tokens"),
                total_output_tokens=data.get("total_output_tokens"),
            )
        if "command" in data:
            return SessionRecord(
                session_id=data["session_id"],
                command=data["command"],
                started_at=data["started_at"],
                ended_at=data["ended_at"],
                duration_s=data["duration_s"],
                exit_code=data.get("exit_code"),
                pty_output=data.get("pty_output", ""),
                file_events=[FileEvent(**fe) for fe in data.get("file_events", [])],
                diffs=[FileDiff(**d) for d in data.get("diffs", [])],
            )
        # Default: HookSessionRecord
        return HookSessionRecord(
            session_id=data["session_id"],
            cwd=data.get("cwd", ""),
            started_at=data.get("started_at"),
            ended_at=data.get("ended_at"),
            duration_s=data.get("duration_s", 0.0),
            transcript_path=data.get("transcript_path"),
            model=data.get("model"),
            messages=data.get("messages", []),
            tool_calls=[ToolCall(**tc) for tc in data.get("tool_calls", [])],
            file_diffs=[FileDiff(**fd) for fd in data.get("file_diffs", [])],
            total_input_tokens=data.get("total_input_tokens"),
            total_output_tokens=data.get("total_output_tokens"),
            tool_token_stats=data.get("tool_token_stats"),
            tool_call_count=data.get("tool_call_count"),
            unique_files_modified=data.get("unique_files_modified"),
            dominant_tool=data.get("dominant_tool"),
            mechanism_savings=data.get("mechanism_savings"),
            hook_policy_snapshot=data.get("hook_policy_snapshot"),
            is_sync=data.get("is_sync", False),
            capture_schema_version=data.get("capture_schema_version", 1),
            capture_source=data.get("capture_source", "native_agent"),
            agent_client=data.get("agent_client"),
            agent_client_version=data.get("agent_client_version"),
            adapter_name=data.get("adapter_name"),
            adapter_version=data.get("adapter_version"),
            model_provider=data.get("model_provider"),
            capture_capabilities=data.get("capture_capabilities", {}),
            capture_warnings=data.get("capture_warnings", []),
            extra_fields=data.get("extra_fields", {}),
        )
    except Exception:
        return None


async def _reprocess_failed_uploads() -> tuple[int, int]:
    """Re-upload every file in ~/.reclaimllm/failed_uploads/.

    Files that upload successfully are deleted. Files that fail again are
    left in place (``_quarantine`` will overwrite them on the next retry).

    Returns:
        (uploaded, failed) counts.
    """
    if not _FAILED_UPLOADS_DIR.exists():
        return 0, 0

    paths = sorted(_FAILED_UPLOADS_DIR.glob("*.json"))
    if not paths:
        return 0, 0

    uploaded = 0
    failed = 0
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            print(
                f"    ! {path.name}: could not parse JSON — skipping",
                file=sys.stderr,
            )
            failed += 1
            continue

        record = _deserialize_record(data)
        if record is None:
            print(
                f"    ! {path.name}: unknown record type — skipping",
                file=sys.stderr,
            )
            failed += 1
            continue

        outcome = await upload_single(record, max_retries=_FAILED_UPLOAD_MAX_RETRIES)
        if getattr(outcome, "successful", outcome is None):
            path.unlink(missing_ok=True)
            uploaded += 1
            print(f"    ✓ {path.name}")
        else:
            failed += 1
            print(f"    ✗ {path.name}")

    return uploaded, failed


# ---------------------------------------------------------------------------
# Discovery + upload orchestration
# ---------------------------------------------------------------------------


def _discover_sessions(providers: list[str]) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = {}
    if "claude" in providers:
        result["claude"] = _iter_claude_sessions()
    if "gemini" in providers:
        result["gemini"] = _iter_gemini_sessions()
    if "codex" in providers:
        result["codex"] = _iter_codex_sessions()
    if "cursor" in providers:
        result["cursor"] = _iter_cursor_sessions()
    if "grok" in providers:
        result["grok"] = _iter_grok_sessions()
    if "antigravity" in providers:
        result["antigravity"] = _iter_antigravity_sessions()
    if "copilot" in providers:
        result["copilot"] = _iter_copilot_sessions()
    if "openclaw" in providers:
        result["openclaw"] = _iter_openclaw_sessions()
    return result


def _parse_session(provider: str, path: Path) -> HookSessionRecord | None:
    try:
        record = None
        if provider == "claude":
            record = _parse_claude_session(path)
        elif provider == "gemini":
            record = _parse_gemini_session(path)
        elif provider == "codex":
            record = _parse_codex_session(path)
        elif provider == "cursor":
            record = _parse_cursor_session(path)
        elif provider == "grok":
            record = _parse_grok_session(path)
        elif provider == "antigravity":
            record = _parse_antigravity_session(path)
        elif provider == "copilot":
            record = _parse_copilot_session(path)
        elif provider == "openclaw":
            record = _parse_openclaw_session(path)
        if record is not None and not record.agent_client:
            client = {
                "claude": "claude_code",
                "gemini": "gemini_cli",
                "codex": "codex",
                "cursor": "cursor",
                "grok": "grok_cli",
                "copilot": "copilot",
                "openclaw": "openclaw",
            }.get(provider)
            if client:
                metadata = native_metadata(
                    client,
                    adapter_name=f"rclm-{provider}-historical",
                    model=record.model,
                    capabilities={
                        "transcript": True,
                        "tool_calls": True,
                        "file_diffs": bool(record.file_diffs),
                    },
                )
                for key, value in metadata.items():
                    setattr(record, key, value)
        return record
    except Exception:
        pass
    return None


async def _upload_all(
    by_provider: dict[str, list[Path]],
    already_synced: set[str],
    *,
    resync: bool = False,
) -> int:
    """Parse and upload all un-synced sessions. Returns count of uploaded records."""
    uploaded = 0
    for provider, paths in by_provider.items():
        new_paths = [p for p in paths if _sync_key(p) not in already_synced]
        if not new_paths:
            continue
        print(f"\n  {provider.capitalize()} ({len(new_paths)} new sessions):")
        for path in new_paths:
            sync_key = _sync_key(path)
            record = _parse_session(provider, path)
            if record is None:
                print(f"    ! {path.name}: empty or unreadable")
                continue
            if resync:
                record.resync = True
            outcome = await upload_single(record)
            if getattr(outcome, "successful", outcome is None):
                already_synced.add(sync_key)
                uploaded += 1
                print(f"    ✓ {path.name}")
            else:
                print(f"    ✗ {path.name}")
    return uploaded


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def prompt_and_run_sync(
    providers: list[str],
    *,
    force_yes: bool = False,
    resync: bool = False,
    failed: bool = False,
) -> None:
    """Discover and upload historical sessions, prompting the user first.

    Args:
        providers: Which providers to scan ("claude", "gemini", "codex", "openclaw").
        force_yes: Skip the confirmation prompt (for rclm-sync --yes).
        resync: Ignore the synced-sessions index and re-upload everything,
                including sessions already uploaded in a previous run.
                The index is updated after a successful resync.
        failed: Reprocess quarantined records from ~/.reclaimllm/failed_uploads/.

    Silently returns when stdin is not a TTY and force_yes is False (CI/piped).
    """
    if not force_yes and not sys.stdin.isatty():
        return

    # --- Failed-upload reprocessing (independent of provider sync) ---
    if failed:
        failed_paths = (
            sorted(_FAILED_UPLOADS_DIR.glob("*.json")) if _FAILED_UPLOADS_DIR.exists() else []
        )
        if not failed_paths:
            print("No failed uploads to reprocess.")
        else:
            print(f"\nFound {len(failed_paths)} failed upload(s) to reprocess.")
            if not force_yes:
                try:
                    answer = input("Reprocess them now? [y/N] ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return
                if answer != "y":
                    return
            print("Reprocessing failed uploads...")

            async def _run_failed() -> tuple[int, int]:
                try:
                    return await _reprocess_failed_uploads()
                finally:
                    await close_session()

            ok, bad = asyncio.run(_run_failed())
            print(f"\nDone. Reprocessed {ok} succeeded, {bad} still failing.")
        return

    # --- Normal historical provider sync ---
    by_provider = _discover_sessions(providers)
    already_synced: set[str] = set() if resync else _load_synced_index()

    new_count = sum(
        1 for paths in by_provider.values() for p in paths if _sync_key(p) not in already_synced
    )
    if new_count == 0:
        if force_yes:
            print("No new sessions to sync.")
        return

    provider_summary = ", ".join(
        f"{len([p for p in paths if _sync_key(p) not in already_synced])} {name}"
        for name, paths in by_provider.items()
        if any(_sync_key(p) not in already_synced for p in paths)
    )
    if resync:
        print(f"\nResync: uploading all {new_count} session(s) ({provider_summary}).")
    else:
        print(f"\nFound {new_count} existing session(s) to sync ({provider_summary}).")

    if not force_yes:
        try:
            answer = input("Upload them to ReclaimLLM now? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if answer != "y":
            return

    print("Syncing historical sessions...")

    async def _run() -> int:
        try:
            return await _upload_all(by_provider, already_synced, resync=resync)
        finally:
            await close_session()

    uploaded = asyncio.run(_run())
    _save_synced_index(already_synced)
    print(f"\nDone. Synced {uploaded} session(s).")


def sync_main() -> None:
    """Entry point for the rclm-sync CLI command.

    Usage:
        rclm-sync                    # all providers, interactive prompt
        rclm-sync --claude           # Claude only
        rclm-sync --gemini --codex   # Gemini + Codex
        rclm-sync --openclaw         # OpenClaw only
        rclm-sync --copilot         # Copilot CLI only
        rclm-sync --grok             # Grok CLI only
        rclm-sync --yes              # skip confirmation prompt
        rclm-sync --resync           # re-upload everything, ignoring prior sync index
        rclm-sync --failed           # reprocess quarantined failed uploads
        rclm-sync --failed --yes     # reprocess without confirmation prompt
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Sync existing coding-agent sessions to ReclaimLLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  %(prog)s                   # scan all providers, ask before uploading
  %(prog)s --claude          # Claude Code only
  %(prog)s --gemini --codex  # Gemini + Codex
  %(prog)s --antigravity     # Antigravity only
  %(prog)s --copilot         # Copilot CLI only
  %(prog)s --grok            # Grok CLI only
  %(prog)s --openclaw        # OpenClaw only
  %(prog)s --yes             # upload without confirmation prompt
  %(prog)s --resync          # re-upload all sessions, ignoring prior sync index
  %(prog)s --resync --yes    # resync without confirmation prompt
  %(prog)s --failed          # reprocess quarantined failed uploads
  %(prog)s --failed --yes    # reprocess failed uploads without confirmation""",
    )
    parser.add_argument("--claude", action="store_true", help="Sync Claude Code sessions")
    parser.add_argument("--gemini", action="store_true", help="Sync Gemini CLI sessions")
    parser.add_argument("--codex", action="store_true", help="Sync Codex CLI sessions")
    parser.add_argument("--openclaw", action="store_true", help="Sync OpenClaw sessions")
    parser.add_argument("--cursor", action="store_true", help="Sync Cursor sessions")
    parser.add_argument("--grok", action="store_true", help="Sync Grok CLI sessions")
    parser.add_argument("--antigravity", action="store_true", help="Sync Antigravity sessions")
    parser.add_argument("--copilot", action="store_true", help="Sync Copilot CLI sessions")
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Upload without confirmation prompt",
    )
    parser.add_argument(
        "--resync",
        action="store_true",
        help="Ignore the synced-sessions index and re-upload all discovered sessions",
    )
    parser.add_argument(
        "--failed",
        action="store_true",
        help="Reprocess quarantined records from ~/.reclaimllm/failed_uploads/",
    )
    args = parser.parse_args()

    providers = [p for p in _HISTORICAL_PROVIDERS if getattr(args, p)]
    if not providers:
        providers = list(_HISTORICAL_PROVIDERS)

    from rclm import _config

    cfg = _config.load()
    if not cfg.get("api_key"):
        print(
            "No API key configured. Run rclm-hooks-install first.",
            file=sys.stderr,
        )
        sys.exit(1)

    prompt_and_run_sync(providers, force_yes=args.yes, resync=args.resync, failed=args.failed)


if __name__ == "__main__":
    sync_main()
