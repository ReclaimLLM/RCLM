"""Grok CLI detection, native hook registration, and session metadata."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

# Grok native hook events mapped to the Claude-shaped handler events.
GROK_EVENT_MAP: dict[str, str] = {
    "SessionStart": "SessionStart",
    "SessionEnd": "SessionEnd",
    "UserPromptSubmit": "UserPromptSubmit",
    "PreToolUse": "PreToolUse",
    "PostToolUse": "PostToolUse",
    "PostToolUseFailure": "PostToolUseFailure",
    "Stop": "Stop",
    "SubagentStop": "SubagentStop",
}

_GROK_TOOL_ALIASES = {
    "run_terminal_command": "Bash",
    "run_terminal_cmd": "Bash",
    "shell": "Bash",
    "read_file": "Read",
    "hashline_read": "Read",
    "write": "Write",
    "search_replace": "Edit",
    "hashline_edit": "Edit",
}

_STATE_NAME = "grok_hooks_state.json"
_BACKUP_SUFFIX = ".rclm-backup"


def grok_home() -> Path:
    override = os.environ.get("GROK_HOME")
    return Path(override).expanduser() if override else Path.home() / ".grok"


def grok_cli_detected() -> bool:
    """Return True when this machine runs Grok CLI as grok, agent, or cursor-agent."""
    if shutil.which("grok"):
        return True
    home = grok_home()
    if (home / "config.toml").is_file() or (home / "hooks").is_dir():
        return True
    for name in ("agent", "cursor-agent"):
        resolved = shutil.which(name)
        if resolved and _command_is_grok(resolved):
            return True
    return False


def _command_is_grok(command: str) -> bool:
    try:
        target = Path(command).resolve()
    except OSError:
        target = Path(command)
    if "grok" in target.name.lower() or "grok" in str(target).lower():
        return True
    try:
        completed = subprocess.run(
            [command, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    output = f"{completed.stdout}\n{completed.stderr}".lower()
    return output.lstrip().startswith("grok ") or "\ngrok " in output


def native_hooks_document(binary: str) -> dict:
    """Return the ~/.grok/hooks JSON document for rclm capture."""
    hooks: dict[str, list[dict]] = {}
    timeouts = {
        "SessionStart": 30,
        "UserPromptSubmit": 30,
        "PreToolUse": 30,
        "PostToolUse": 600,
        "PostToolUseFailure": 30,
        "Stop": 600,
        "SubagentStop": 600,
        "SessionEnd": 30,
    }
    command_binary = shlex.quote(binary)
    for event, handler_event in GROK_EVENT_MAP.items():
        hooks[event] = [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{command_binary} {handler_event}",
                        "timeout": timeouts[event],
                    }
                ]
            }
        ]
    return {"hooks": hooks}


def is_grok_hook_payload(payload: dict) -> bool:
    """Grok native and Claude-compat hooks send snake_case hookEventName plus workspaceRoot."""
    event = payload.get("hookEventName")
    return (
        isinstance(event, str)
        and event == event.lower()
        and "_" in event
        and "workspaceRoot" in payload
        and not payload.get("cursor_version")
    )


def grok_tool_alias(tool_name: str) -> str:
    return _GROK_TOOL_ALIASES.get(tool_name, tool_name)


def normalize_grok_tool_input(tool_name: str, tool_input: object) -> object:
    if not isinstance(tool_input, dict):
        return tool_input
    if grok_tool_alias(tool_name) != "Read" or tool_input.get("file_path"):
        return tool_input
    for key in ("path", "target_file", "filePath"):
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            updated = dict(tool_input)
            updated["file_path"] = value
            return updated
    return tool_input


def rewrite_grok_dlp_delta(original: object, delta: object) -> object:
    """Put a DLP path rewrite back on the key Grok's file tool actually reads."""
    if not isinstance(original, dict) or not isinstance(delta, dict):
        return delta
    new_path = delta.get("file_path")
    if not isinstance(new_path, str) or "file_path" in original:
        return delta
    updated = dict(delta)
    for key in ("path", "target_file", "filePath"):
        value = original.get(key)
        if isinstance(value, str) and value:
            updated[key] = new_path
            updated.pop("file_path", None)
            return updated
    return delta


def grok_session_dir(session_id: str) -> Path:
    return grok_home() / "agent-host" / "sessions" / session_id


def grok_session_model(session_id: str) -> str | None:
    path = grok_session_dir(session_id) / "grok-session-model"
    try:
        model = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    except (OSError, IndexError):
        model = ""
    if model:
        return model
    usage_path = grok_session_dir(session_id) / "usage.json"
    try:
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    session = usage.get("session") if isinstance(usage, dict) else None
    if isinstance(session, dict):
        primary = session.get("primaryModelId")
        if isinstance(primary, str) and primary.strip():
            return primary.strip()
    return None


def grok_session_title(session_id: str) -> str | None:
    path = grok_session_dir(session_id) / "meta.json"
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    title = meta.get("title") if isinstance(meta, dict) else None
    if isinstance(title, str) and title.strip():
        return title.strip()[:200]
    return None


def grok_session_exists(session_id: str) -> bool:
    return grok_session_dir(session_id).is_dir()


def state_path() -> Path:
    return Path.home() / ".reclaimllm" / _STATE_NAME


def _read_state() -> dict:
    path = state_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_state(data: dict) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def _section_bounds(lines: list[str], header: str) -> tuple[int, int] | None:
    start = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped == header:
            start = index
            continue
        if start is not None and stripped.startswith("[") and stripped.endswith("]"):
            return start, index
    if start is None:
        return None
    return start, len(lines)


def _toml_bool(value: str) -> bool | None:
    lowered = value.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def read_compat_cursor_hooks(config_text: str) -> bool | None:
    lines = config_text.splitlines()
    bounds = _section_bounds(lines, "[compat.cursor]")
    if bounds is None:
        return None
    start, end = bounds
    for line in lines[start + 1 : end]:
        stripped = line.strip()
        if stripped.startswith("hooks") and "=" in stripped:
            return _toml_bool(stripped.split("=", 1)[1])
    return None


def disable_cursor_hook_scan(config_path: Path) -> None:
    """Stop Grok from loading ~/.cursor/hooks.json, preserving the rest of config.toml."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    original = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    previous = read_compat_cursor_hooks(original)
    state = _read_state()
    if state.get("compat_cursor_hooks_set_by_rclm") and previous is False:
        return
    if "compat_cursor_hooks_previous" not in state:
        state["compat_cursor_hooks_previous"] = previous
        state["compat_cursor_hooks_section_existed"] = "[compat.cursor]" in original
        state["config_path"] = str(config_path)
    if original and not config_path.with_name(config_path.name + _BACKUP_SUFFIX).exists():
        backup = config_path.with_name(config_path.name + _BACKUP_SUFFIX)
        backup.write_text(original, encoding="utf-8")
        os.chmod(backup, 0o600)
        state["backup_path"] = str(backup)
    if previous is False:
        state["compat_cursor_hooks_set_by_rclm"] = False
        _write_state(state)
        return

    lines = original.splitlines()
    bounds = _section_bounds(lines, "[compat.cursor]")
    if bounds is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend(["[compat.cursor]", "hooks = false"])
    else:
        start, end = bounds
        replaced = False
        for index in range(start + 1, end):
            stripped = lines[index].strip()
            if stripped.startswith("hooks") and "=" in stripped:
                indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
                lines[index] = f"{indent}hooks = false"
                replaced = True
                break
        if not replaced:
            lines.insert(start + 1, "hooks = false")
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(config_path, 0o600)
    state["compat_cursor_hooks_set_by_rclm"] = True
    _write_state(state)


def restore_cursor_hook_scan(config_path: Path) -> None:
    """Undo the compat.cursor.hooks edit recorded at install time."""
    state = _read_state()
    if not state.get("compat_cursor_hooks_set_by_rclm"):
        if state_path().exists() and not state.get("cursor_hook_entries_set_by_rclm"):
            state_path().unlink()
        return
    if not config_path.is_file():
        return
    previous = state.get("compat_cursor_hooks_previous")
    section_existed = bool(state.get("compat_cursor_hooks_section_existed"))
    lines = config_path.read_text(encoding="utf-8").splitlines()
    bounds = _section_bounds(lines, "[compat.cursor]")
    if bounds is None:
        return
    start, end = bounds
    kept: list[str] = []
    for line in lines[start + 1 : end]:
        stripped = line.strip()
        if stripped.startswith("hooks") and "=" in stripped:
            if previous is True:
                indent = line[: len(line) - len(line.lstrip())]
                kept.append(f"{indent}hooks = true")
            elif previous is False:
                kept.append(line)
            continue
        kept.append(line)
    if not section_existed and not any(item.strip() for item in kept):
        new_lines = lines[:start] + lines[end:]
    else:
        new_lines = lines[: start + 1] + kept + lines[end:]
    text = "\n".join(new_lines).rstrip() + "\n"
    config_path.write_text(text, encoding="utf-8")
    os.chmod(config_path, 0o600)
    state["compat_cursor_hooks_set_by_rclm"] = False
    _write_state(state)


def enable_cursor_hook_entries(config_path: Path) -> None:
    """Fallback when native Grok hooks cannot be installed."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    original = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    state = _read_state()
    if original and not config_path.with_name(config_path.name + _BACKUP_SUFFIX).exists():
        backup = config_path.with_name(config_path.name + _BACKUP_SUFFIX)
        backup.write_text(original, encoding="utf-8")
        os.chmod(backup, 0o600)
        state["backup_path"] = str(backup)
    lines = original.splitlines()
    bounds = _section_bounds(lines, "[features]")
    already_on = False
    if bounds is not None:
        start, end = bounds
        for line in lines[start + 1 : end]:
            stripped = line.strip()
            if stripped.startswith("cursor_hook_entries") and "=" in stripped:
                already_on = _toml_bool(stripped.split("=", 1)[1]) is True
    if already_on:
        if not state.get("cursor_hook_entries_set_by_rclm"):
            state["cursor_hook_entries_set_by_rclm"] = False
            _write_state(state)
        return
    if bounds is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend(["[features]", "cursor_hook_entries = true"])
    else:
        start, end = bounds
        replaced = False
        for index in range(start + 1, end):
            stripped = lines[index].strip()
            if stripped.startswith("cursor_hook_entries") and "=" in stripped:
                indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
                lines[index] = f"{indent}cursor_hook_entries = true"
                replaced = True
                break
        if not replaced:
            lines.insert(start + 1, "cursor_hook_entries = true")
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(config_path, 0o600)
    state["cursor_hook_entries_set_by_rclm"] = True
    state["config_path"] = str(config_path)
    _write_state(state)


def restore_cursor_hook_entries(config_path: Path) -> None:
    state = _read_state()
    if not state.get("cursor_hook_entries_set_by_rclm") or not config_path.is_file():
        return
    lines = config_path.read_text(encoding="utf-8").splitlines()
    bounds = _section_bounds(lines, "[features]")
    if bounds is None:
        return
    start, end = bounds
    kept = [
        line
        for line in lines[start + 1 : end]
        if not (line.strip().startswith("cursor_hook_entries") and "=" in line)
    ]
    if not any(item.strip() for item in kept):
        new_lines = lines[:start] + lines[end:]
    else:
        new_lines = lines[: start + 1] + kept + lines[end:]
    config_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
    os.chmod(config_path, 0o600)
    state["cursor_hook_entries_set_by_rclm"] = False
    _write_state(state)
