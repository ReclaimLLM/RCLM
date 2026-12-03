"""Per-CLI specs for the live E2E hook suite.

Installed events come from the installer's own _*_HOOKS_TO_INJECT dicts, so a new
hook added there is automatically checked against the user's global config.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rclm.hooks import installer

from .harness import events_in

ArgvBuilder = Callable[[str, Path, "str | None"], list[str]]


@dataclass(frozen=True)
class ClientSpec:
    name: str  # hook_health client name and RCLM_E2E_CLIENTS token
    binary: str  # CLI executable
    hook_binary: str  # rclm-*-hooks command in the installed config
    config_path: Path
    hooks_to_inject: dict
    argv: ArgvBuilder  # (prompt, workspace, resume_id) -> argv
    # Output fragments meaning "CLI not logged in": skip instead of failing the hook check.
    auth_errors: tuple[str, ...] = ()

    @property
    def installed_events(self) -> set[str]:
        return events_in(self.hooks_to_inject)


def _model_flag(flag: str, client: str, default: str | None = None) -> list[str]:
    model = os.environ.get(f"RCLM_E2E_MODEL_{client.upper()}") or default
    return [flag, model] if model else []


def _claude(prompt: str, ws: Path, resume_id: str | None) -> list[str]:
    del ws
    resume = ["--resume", resume_id] if resume_id else []
    return [
        "claude",
        "-p",
        prompt,
        "--output-format",
        "json",
        "--dangerously-skip-permissions",
        *_model_flag("--model", "claude", "haiku"),
        *resume,
    ]


def _codex(prompt: str, ws: Path, resume_id: str | None) -> list[str]:
    common = [
        "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        "--dangerously-bypass-hook-trust",
        "--skip-git-repo-check",
        *_model_flag("-m", "codex"),
    ]
    if resume_id:
        return ["codex", "exec", "resume", *common, resume_id, prompt]
    return ["codex", "exec", *common, "-C", str(ws), prompt]


def _cursor(prompt: str, ws: Path, resume_id: str | None) -> list[str]:
    resume = ["--resume", resume_id] if resume_id else []
    return [
        "cursor-agent",
        "-p",
        "--output-format",
        "json",
        "--force",
        "--trust",
        "--workspace",
        str(ws),
        *_model_flag("--model", "cursor"),
        *resume,
        prompt,
    ]


def _antigravity(prompt: str, ws: Path, resume_id: str | None) -> list[str]:
    del ws
    resume = ["--conversation", resume_id] if resume_id else []
    return [
        "agy",
        "-p",
        prompt,
        "--dangerously-skip-permissions",
        *_model_flag("--model", "antigravity"),
        *resume,
    ]


def _gemini(prompt: str, ws: Path, resume_id: str | None) -> list[str]:
    del ws
    resume = ["--resume", resume_id] if resume_id else []
    return ["gemini", "-p", prompt, "--yolo", *_model_flag("-m", "gemini"), *resume]


def _copilot(prompt: str, ws: Path, resume_id: str | None) -> list[str]:
    del ws
    resume = [f"--resume={resume_id}"] if resume_id else []
    return [
        "copilot",
        "--no-auto-update",
        "--no-custom-instructions",
        "--disable-builtin-mcps",
        "--disable-mcp-server=reclaimllm",
        "--available-tools=bash",
        "--allow-tool=shell(cat:*)",
        "--allow-tool=shell(rclm-compress:*)",
        "--silent",
        *_model_flag("--model", "copilot"),
        *resume,
        "-p",
        prompt,
    ]


_HOME = Path.home()

CLIENTS: dict[str, ClientSpec] = {
    spec.name: spec
    for spec in (
        ClientSpec(
            "claude",
            "claude",
            "rclm-claude-hooks",
            _HOME / ".claude" / "settings.json",
            installer._CLAUDE_HOOKS_TO_INJECT,
            _claude,
            ("Invalid API key", "Please run /login", "Not logged in"),
        ),
        ClientSpec(
            "codex",
            "codex",
            "rclm-codex-hooks",
            _HOME / ".codex" / "hooks.json",
            installer._CODEX_HOOKS_TO_INJECT,
            _codex,
            ("Not logged in", "codex login"),
        ),
        ClientSpec(
            "cursor",
            "cursor-agent",
            "rclm-cursor-hooks",
            _HOME / ".cursor" / "hooks.json",
            installer._CURSOR_HOOKS_TO_INJECT,
            _cursor,
            ("Authentication required", "cursor-agent login"),
        ),
        ClientSpec(
            "antigravity",
            "agy",
            "rclm-antigravity-hooks",
            _HOME / ".gemini" / "config" / "hooks.json",
            installer._ANTIGRAVITY_HOOKS_TO_INJECT,
            _antigravity,
        ),
        ClientSpec(
            "copilot",
            "copilot",
            "rclm-copilot-hooks",
            Path(os.environ.get("COPILOT_HOME") or _HOME / ".copilot") / "hooks" / "rclm.json",
            installer._COPILOT_HOOKS_TO_INJECT,
            _copilot,
            ("Please run /login", "Not logged in", "No authentication information found"),
        ),
        ClientSpec(
            "gemini",
            "gemini",
            "rclm-gemini-hooks",
            _HOME / ".gemini" / "settings.json",
            installer._GEMINI_HOOKS_TO_INJECT,
            _gemini,
            ("must specify the GEMINI_API_KEY", "Please set an Auth method"),
        ),
    )
}
