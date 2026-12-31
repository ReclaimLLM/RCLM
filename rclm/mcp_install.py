"""Install ReclaimLLM MCP server configuration into supported local clients."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

_SERVER_NAME = "reclaimllm"
_MCP_TOOL_TIMEOUT_SECONDS = 600
_MCP_TOOL_TIMEOUT_MILLISECONDS = _MCP_TOOL_TIMEOUT_SECONDS * 1000
_DEFAULT_MCP_PROFILE = "runtime"
_VALID_MCP_PROFILES = ("runtime", "full", "analytics")


def _resolve_binary() -> str:
    resolved = shutil.which("rclm-mcp")
    if resolved:
        return resolved
    candidate = Path(sys.executable).parent / "rclm-mcp"
    if candidate.exists():
        return str(candidate)
    return "rclm-mcp"


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        backup = path.with_suffix(".bak")
        try:
            path.rename(backup)
            print(
                f"Warning: {path} contained invalid JSON; backed up to {backup}.",
                file=sys.stderr,
            )
        except OSError:
            print(
                f"Warning: {path} contains invalid JSON and could not be backed up; overwriting.",
                file=sys.stderr,
            )
        return {}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _mcp_args(profile: str = _DEFAULT_MCP_PROFILE) -> list[str]:
    if profile not in _VALID_MCP_PROFILES:
        valid = ", ".join(_VALID_MCP_PROFILES)
        raise ValueError(f"Invalid MCP profile {profile!r}; expected one of: {valid}")
    return ["--profile", profile]


def _mcp_json_entry(command: str, profile: str = _DEFAULT_MCP_PROFILE) -> dict:
    return {
        "command": command,
        "args": _mcp_args(profile),
        "timeout": _MCP_TOOL_TIMEOUT_MILLISECONDS,
    }


def _install_json_mcp(path: Path, command: str, profile: str = _DEFAULT_MCP_PROFILE) -> None:
    data = _load_json(path)
    servers = data.setdefault("mcpServers", {})
    servers[_SERVER_NAME] = _mcp_json_entry(command, profile=profile)
    _write_json(path, data)
    print(f"rclm MCP server installed into {path}")


def _install_vscode_mcp(path: Path, command: str, profile: str = _DEFAULT_MCP_PROFILE) -> None:
    data = _load_json(path)
    key = "servers" if "servers" in data or "mcpServers" not in data else "mcpServers"
    servers = data.setdefault(key, {})
    servers[_SERVER_NAME] = _mcp_json_entry(command, profile=profile)
    _write_json(path, data)
    print(f"rclm MCP server installed into {path}")


def _toml_string(value: str) -> str:
    return json.dumps(value)


def _codex_block(command: str, profile: str = _DEFAULT_MCP_PROFILE) -> str:
    args_toml = ", ".join(_toml_string(arg) for arg in _mcp_args(profile))
    return (
        f"[mcp_servers.{_SERVER_NAME}]\n"
        f"command = {_toml_string(command)}\n"
        f"args = [{args_toml}]\n"
        f"tool_timeout_sec = {_MCP_TOOL_TIMEOUT_SECONDS}\n"
    )


def _install_codex_mcp(path: Path, command: str, profile: str = _DEFAULT_MCP_PROFILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = existing.splitlines()
    output: list[str] = []
    i = 0
    target_prefix = f"[mcp_servers.{_SERVER_NAME}"
    while i < len(lines):
        if lines[i].strip().startswith(target_prefix):
            i += 1
            while i < len(lines):
                stripped = lines[i].strip()
                if stripped.startswith("[") and stripped.endswith("]"):
                    if stripped.startswith(target_prefix):
                        i += 1
                        continue
                    break
                i += 1
            continue
        output.append(lines[i])
        i += 1

    text = "\n".join(output).rstrip()
    if text:
        text += "\n\n"
    text += _codex_block(command, profile=profile)
    path.write_text(text, encoding="utf-8")
    print(f"rclm MCP server installed into {path}")


def install_mcp(
    use_global: bool = True,
    providers: list[str] | None = None,
    profile: str = _DEFAULT_MCP_PROFILE,
) -> list[Path]:
    """Install ReclaimLLM MCP config for the given providers (default: all)."""
    _mcp_args(profile)
    command = _resolve_binary()
    root = Path.home() if use_global else Path(".")
    if providers is None:
        providers = ["claude", "gemini", "cursor", "codex", "antigravity", "copilot"]

    installed: list[Path] = []

    if "claude" in providers:
        # Global: ~/.claude.json; local: .claude/mcp.json
        # ~/.claude/settings.json mcpServers key is ignored by Claude Code CLI.
        path = Path.home() / ".claude.json" if use_global else root / ".claude" / "mcp.json"
        _install_json_mcp(path, command, profile=profile)
        installed.append(path)
    if "gemini" in providers:
        path = root / ".gemini" / "settings.json"
        _install_json_mcp(path, command, profile=profile)
        installed.append(path)
    if "cursor" in providers:
        path = root / ".cursor" / "mcp.json"
        _install_json_mcp(path, command, profile=profile)
        installed.append(path)
    if "codex" in providers:
        path = root / ".codex" / "config.toml"
        _install_codex_mcp(path, command, profile=profile)
        installed.append(path)
    if "antigravity" in providers:
        # Global: ~/.gemini/config/mcp_config.json; local: .agents/mcp_config.json
        path = (
            Path.home() / ".gemini" / "config" / "mcp_config.json"
            if use_global
            else root / ".agents" / "mcp_config.json"
        )
        _install_json_mcp(path, command, profile=profile)
        installed.append(path)
    if "copilot" in providers or "vscode" in providers:
        # Global: ~/.copilot/mcp-config.json; local: .vscode/mcp.json
        if use_global:
            path = Path.home() / ".copilot" / "mcp-config.json"
            _install_json_mcp(path, command, profile=profile)
        else:
            path = root / ".vscode" / "mcp.json"
            _install_vscode_mcp(path, command, profile=profile)
        installed.append(path)

    return installed
