"""Merge rclm hooks into Claude Code, Gemini CLI, Codex CLI, Cursor, OpenClaw,
Antigravity, and/or GitHub Copilot (VS Code) settings.

Installs globally (home directory) by default. Pass --local to install into
the current project directory instead.

When no provider flag is given, Claude Code, Gemini CLI, Codex CLI, Cursor,
Antigravity, and GitHub Copilot are installed. OpenClaw is opt-in only — pass --openclaw
explicitly.

Usage:
    rclm-hooks-install                            # default providers, global
    rclm-hooks-install --local                    # file-based providers, current dir
    rclm-hooks-install --claude                   # Claude Code only, global
    rclm-hooks-install --copilot                  # GitHub Copilot (VS Code) only, global
    rclm-hooks-install --gemini                   # Gemini CLI only, global
    rclm-hooks-install --codex                    # Codex CLI only, global
    rclm-hooks-install --openclaw                 # OpenClaw only, global (opt-in)
    rclm-hooks-install --antigravity              # Antigravity only, global
    rclm-hooks-install --claude --codex           # Claude + Codex, global
    rclm-hooks-install --api-key=<key>            # explicit key (skips browser)
    rclm-hooks-install --no-compress               # disable cross-client text compression
    rclm-hooks-install --no-dlp                    # explicitly disable env-file DLP
    rclm-hooks-install --no-with-mcp               # skip installing ReclaimLLM MCP server
    rclm-hooks-install --no-statusline             # skip the Claude Code statusline
    rclm-hooks-install --no-handoff-advisor        # skip Claude handoff suggestions
    rclm-hooks-install --brevity                   # inject brevity instruction at session start (Claude only)
    rclm-hooks-install --start-brief               # inject local layout card at session start (Claude only)

--with-mcp, --read-cache, --loop-breaker, --compress, --statusline, --handoff-advisor, and
--dlp are on by default; pass the --no-<flag> form to opt out. --context-pack, --start-brief,
--shadow-mode, --brevity, and --image-lifecycle are off by default; pass the flag to opt in.
Credentials and preferences are stored in ~/.reclaimllm/config.json and reused on subsequent runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

from rclm import _config, auth
from rclm.auth import DEFAULT_BACKEND_SERVER_URL, DEFAULT_FRONTEND_URL
from rclm.hooks import image_lifecycle
from rclm.hooks.handoff_advisor import (
    DEFAULT_TOKEN_THRESHOLD,
    DEFAULT_TOOL_CALL_THRESHOLD,
    TOKEN_THRESHOLD_KEY,
    TOOL_CALL_THRESHOLD_KEY,
)

# ---------------------------------------------------------------------------
# Hook command definitions
# ---------------------------------------------------------------------------

_CLAUDE_HOOKS_TO_INJECT: dict[str, list[dict]] = {
    "SessionStart": [
        {
            "matcher": "startup",
            "hooks": [{"type": "command", "command": "rclm-claude-hooks SessionStart"}],
        },
        {
            "matcher": "resume",
            "hooks": [{"type": "command", "command": "rclm-claude-hooks SessionStart"}],
        },
    ],
    "SessionEnd": [{"hooks": [{"type": "command", "command": "rclm-claude-hooks SessionEnd"}]}],
    "PreToolUse": [
        {
            "matcher": "",
            "hooks": [{"type": "command", "command": "rclm-claude-hooks PreToolUse"}],
        }
    ],
    "PostToolUse": [
        {
            "matcher": "",
            "hooks": [{"type": "command", "command": "rclm-claude-hooks PostToolUse"}],
        }
    ],
    "PostToolUseFailure": [
        {
            "matcher": "",
            "hooks": [{"type": "command", "command": "rclm-claude-hooks PostToolUseFailure"}],
        }
    ],
    "UserPromptSubmit": [
        {
            "hooks": [
                {
                    "type": "command",
                    "command": "rclm-claude-hooks UserPromptSubmit",
                }
            ]
        }
    ],
    "Stop": [{"hooks": [{"type": "command", "command": "rclm-claude-hooks Stop"}]}],
    "SubagentStop": [{"hooks": [{"type": "command", "command": "rclm-claude-hooks SubagentStop"}]}],
}

_GEMINI_HOOKS_TO_INJECT: dict[str, list[dict]] = {
    "SessionStart": [{"hooks": [{"type": "command", "command": "rclm-gemini-hooks SessionStart"}]}],
    "BeforeAgent": [{"hooks": [{"type": "command", "command": "rclm-gemini-hooks BeforeAgent"}]}],
    "AfterAgent": [{"hooks": [{"type": "command", "command": "rclm-gemini-hooks AfterAgent"}]}],
    "AfterTool": [
        {
            "matcher": "",
            "hooks": [{"type": "command", "command": "rclm-gemini-hooks AfterTool"}],
        }
    ],
    "SessionEnd": [{"hooks": [{"type": "command", "command": "rclm-gemini-hooks SessionEnd"}]}],
}

# Codex hooks.json uses the same nested format as Claude Code settings.json.
_CODEX_HOOKS_TO_INJECT: dict[str, list[dict]] = {
    "SessionStart": [{"hooks": [{"type": "command", "command": "rclm-codex-hooks SessionStart"}]}],
    "UserPromptSubmit": [
        {
            "hooks": [
                {
                    "type": "command",
                    "command": "rclm-codex-hooks UserPromptSubmit",
                }
            ]
        }
    ],
    "PreToolUse": [
        {
            # Was "Bash" — widened so tool_input (URL/viewport args) is captured
            # for non-Bash (MCP) tool calls too, e.g. for --image-lifecycle
            # measurement. Matches Gemini's own AfterTool empty-matcher
            # convention above. Confirmed empirically that Codex CLI fires this
            # hook for MCP tool calls once unrestricted.
            "matcher": "",
            "hooks": [{"type": "command", "command": "rclm-codex-hooks PreToolUse"}],
        }
    ],
    "PostToolUse": [
        {
            # Was "Bash" — same reasoning as PreToolUse above. codex_handler.py's
            # _handle_post_tool_use branches on the real tool_name and leaves the
            # Bash-shaped pipeline (DLP/read-cache/dedupe) untouched.
            "matcher": "",
            "hooks": [{"type": "command", "command": "rclm-codex-hooks PostToolUse"}],
        }
    ],
    "Stop": [{"hooks": [{"type": "command", "command": "rclm-codex-hooks Stop"}]}],
}

# Cursor hooks.json format: {"version": 1, "hooks": {"event": [{"command": "..."}]}}
_CURSOR_HOOKS_TO_INJECT: dict[str, list[dict]] = {
    "preToolUse": [{"command": "rclm-cursor-hooks preToolUse"}],
    "postToolUse": [{"command": "rclm-cursor-hooks postToolUse"}],
    "postToolUseFailure": [{"command": "rclm-cursor-hooks postToolUseFailure"}],
    "subagentStart": [{"command": "rclm-cursor-hooks subagentStart"}],
    "subagentStop": [{"command": "rclm-cursor-hooks subagentStop"}],
    "beforeSubmitPrompt": [{"command": "rclm-cursor-hooks beforeSubmitPrompt"}],
    "beforeShellExecution": [{"command": "rclm-cursor-hooks beforeShellExecution"}],
    "beforeMCPExecution": [{"command": "rclm-cursor-hooks beforeMCPExecution"}],
    "afterShellExecution": [{"command": "rclm-cursor-hooks afterShellExecution"}],
    "afterMCPExecution": [{"command": "rclm-cursor-hooks afterMCPExecution"}],
    "afterFileEdit": [{"command": "rclm-cursor-hooks afterFileEdit"}],
    "beforeReadFile": [{"command": "rclm-cursor-hooks beforeReadFile"}],
    "beforeTabFileRead": [{"command": "rclm-cursor-hooks beforeTabFileRead"}],
    "afterTabFileEdit": [{"command": "rclm-cursor-hooks afterTabFileEdit"}],
    "afterAgentResponse": [{"command": "rclm-cursor-hooks afterAgentResponse"}],
    "afterAgentThought": [{"command": "rclm-cursor-hooks afterAgentThought"}],
    "stop": [{"command": "rclm-cursor-hooks stop"}],
    "sessionStart": [{"command": "rclm-cursor-hooks sessionStart"}],
    "sessionEnd": [{"command": "rclm-cursor-hooks sessionEnd"}],
    "preCompact": [{"command": "rclm-cursor-hooks preCompact"}],
}

# Cursor fails open by default: a crashed, slow, or silent hook lets the action
# through (https://cursor.com/docs/agent/hooks, "failClosed"). The shell gate
# carries the egress guard, so it blocks on failure unless the user opts out
# with --fail-open. Other events enforce nothing, and blocking them on failure
# would only add lockout risk. The handler must therefore always print an
# explicit permission for these events -- "no output" also counts as failure.
CURSOR_FAIL_CLOSED_EVENTS = frozenset({"beforeShellExecution"})
# Generous so a cold Python start is never mistaken for a failure.
_CURSOR_FAIL_CLOSED_TIMEOUT_S = 30
# Keys rclm owns on its own Cursor hook entries; synced on every install.
_CURSOR_OWNED_KEYS = ("command", "failClosed", "timeout")

# Antigravity hooks.json format: {"<hook-name>": {"<EventName>": [entries]}} --
# keyed by an arbitrary hook name we choose, not by event name (unlike Claude/
# Codex/Gemini). Stop provides capture. PreToolUse is retained for the verified
# read-cap and command-compaction contract; the no-op PostToolUse hook is not
# installed. Stop entries are a flat list of handler objects.
# Confirmed against the installed CLI's own docs
# (~/.gemini/antigravity-cli/builtin/skills/agy-customizations/docs/hooks.md).
_ANTIGRAVITY_HOOK_NAME = "rclm-antigravity-hooks"
_ANTIGRAVITY_HOOKS_TO_INJECT: dict = {
    _ANTIGRAVITY_HOOK_NAME: {
        "PreInvocation": [
            {"type": "command", "command": "rclm-antigravity-hooks PreInvocation", "timeout": 30}
        ],
        "PostInvocation": [
            {"type": "command", "command": "rclm-antigravity-hooks PostInvocation", "timeout": 30}
        ],
        "PreToolUse": [
            {
                "matcher": "",
                "hooks": [
                    {
                        "type": "command",
                        "command": "rclm-antigravity-hooks PreToolUse",
                        "timeout": 30,
                    }
                ],
            }
        ],
        "PostToolUse": [
            {
                "matcher": "",
                "hooks": [
                    {
                        "type": "command",
                        "command": "rclm-antigravity-hooks PostToolUse",
                        "timeout": 30,
                    }
                ],
            }
        ],
        "Stop": [{"type": "command", "command": "rclm-antigravity-hooks Stop", "timeout": 30}],
    }
}

# VS Code / GitHub Copilot hooks format: {"hooks": {"EventName": [{"type": "command", "command": "...", "timeout": 30}]}}
_COPILOT_HOOKS_TO_INJECT: dict[str, list[dict]] = {
    "SessionStart": [
        {"type": "command", "command": "rclm-copilot-hooks SessionStart", "timeout": 30}
    ],
    "UserPromptSubmit": [
        {"type": "command", "command": "rclm-copilot-hooks UserPromptSubmit", "timeout": 30}
    ],
    "PreToolUse": [{"type": "command", "command": "rclm-copilot-hooks PreToolUse", "timeout": 30}],
    "PostToolUse": [
        {"type": "command", "command": "rclm-copilot-hooks PostToolUse", "timeout": 30}
    ],
    "Stop": [{"type": "command", "command": "rclm-copilot-hooks Stop", "timeout": 30}],
}


# ---------------------------------------------------------------------------
# Flag parsing
# ---------------------------------------------------------------------------


def _parse_flags() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install rclm hooks (default providers, global by default)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  %(prog)s                          # default providers, global (~/.claude, ~/.gemini, ~/.codex, ~/.cursor, ~/.gemini/config)
  %(prog)s --local                  # file-based providers, current project directory
  %(prog)s --claude                 # Claude Code only
  %(prog)s --gemini                   # Gemini CLI only
  %(prog)s --codex                  # Codex CLI only
  %(prog)s --cursor                 # Cursor only
  %(prog)s --openclaw               # OpenClaw only (opt-in, not installed by default)
  %(prog)s --antigravity            # Antigravity only
  %(prog)s --claude --cursor         # Claude Code + Cursor
  %(prog)s --api-key=<key>          # explicit key (skips browser prompt)
  %(prog)s --include-folder=/repo   # only upload sessions from this folder
  %(prog)s --no-compress            # disable cross-client text compression
  %(prog)s --no-with-mcp            # skip registering the ReclaimLLM MCP server
  %(prog)s --no-statusline          # skip the Claude Code statusline
  %(prog)s --no-handoff-advisor     # skip Claude handoff suggestions

--with-mcp, --read-cache, --loop-breaker, --compress, --statusline, --handoff-advisor, and --dlp are on by default.
Subsequent installs without --api-key reuse the saved config.""",
    )

    parser.add_argument(
        "--claude",
        action="store_true",
        help="Install hooks for Claude Code (one of possibly several providers)",
    )
    parser.add_argument(
        "--gemini",
        action="store_true",
        help="Install hooks for Gemini CLI",
    )
    parser.add_argument(
        "--codex",
        action="store_true",
        help="Install hooks for OpenAI Codex CLI",
    )
    parser.add_argument(
        "--cursor",
        action="store_true",
        help="Install hooks for Cursor IDE",
    )
    parser.add_argument(
        "--grok",
        action="store_true",
        help="Install native hooks for Grok CLI",
    )
    parser.add_argument(
        "--openclaw",
        action="store_true",
        help="Install plugin hooks for OpenClaw",
    )
    parser.add_argument(
        "--antigravity",
        action="store_true",
        help="Install hooks for Antigravity (capture, DLP, egress)",
    )
    parser.add_argument(
        "--copilot",
        action="store_true",
        help="Install hooks for GitHub Copilot in VS Code",
    )
    parser.add_argument(
        "--vscode",
        action="store_true",
        help="Alias for --copilot",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Install into the current project directory instead of the home directory",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Reinstall hooks and re-enroll device check-in (coverage repair path)",
    )
    parser.add_argument(
        "--heartbeat",
        action="store_true",
        help=(
            "Install the OS heartbeat timer (LaunchAgent / systemd user timer). "
            "Also installed automatically when the org requires heartbeat"
        ),
    )
    parser.add_argument(
        "--api-key",
        help="API key for ReclaimLLM server authentication",
    )
    parser.add_argument(
        "--server-url",
        default=None,
        help=f"ReclaimLLM server URL (default: {DEFAULT_BACKEND_SERVER_URL})",
    )
    parser.add_argument(
        "--include-folder",
        action="append",
        default=[],
        metavar="PATH_OR_GLOB",
        help=(
            "Only upload sessions whose cwd or transcript path is under this folder. "
            "Repeat to allow multiple folders. Stored in redaction.include_folders."
        ),
    )
    parser.add_argument(
        "--exclude-folder",
        action="append",
        default=[],
        metavar="PATH_OR_GLOB",
        help=(
            "Skip uploads whose cwd or transcript path is under this folder. Repeat to "
            "block multiple folders. Stored in redaction.exclude_folders."
        ),
    )
    parser.add_argument(
        "--compress",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Native-hook context compression for Claude Code, Codex, and Cursor. On by "
            "default; pass --no-compress to disable"
        ),
    )
    parser.add_argument(
        "--dedupe",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Deduplicate supported identical large tool results. Off by default; pass "
            "--dedupe to enable"
        ),
    )
    parser.add_argument(
        "--dlp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=("Data Loss Prevention for env-file secrets. On by default; pass --no-dlp to disable"),
    )
    fail_mode = parser.add_mutually_exclusive_group()
    fail_mode.add_argument(
        "--fail-open",
        dest="fail_closed",
        action="store_false",
        default=None,
        help=(
            "Cursor only: let shell commands run if the rclm shell hook crashes or times out. "
            "By default a failed hook blocks the command (failClosed)"
        ),
    )
    fail_mode.add_argument(
        "--fail-closed",
        dest="fail_closed",
        action="store_true",
        default=None,
        help="Cursor only: restore the default of blocking shell commands when the hook fails",
    )
    parser.add_argument(
        "--brevity",
        action="store_true",
        help=(
            "Claude Code only: inject a brevity instruction at session start to reduce "
            "verbose output. Advisory only, off by default. Savings are a cohort estimate, "
            "not a per-session measured figure"
        ),
    )
    parser.add_argument(
        "--loop-breaker",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Loop detection (Claude only): flag repeated identical tool calls or repeated "
            "failures on the same file, escalating to a permission prompt if the pattern "
            "continues. On by default; pass --no-loop-breaker to disable"
        ),
    )
    parser.add_argument(
        "--read-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Read-cache/diff-on-change (Claude only): repeat reads of an unchanged file are "
            "replaced with a short notice instead of the full content again. On by default; "
            "pass --no-read-cache to disable"
        ),
    )
    parser.add_argument(
        "--with-mcp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Also install the ReclaimLLM MCP server into supported local MCP clients. On by "
            "default; pass --no-with-mcp to skip"
        ),
    )
    parser.add_argument(
        "--statusline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Claude Code and Codex statusline showing context usage, rate limits, model, "
            "git branch, etc. On by default; pass --no-statusline to disable. "
            "An existing statusLine is backed up and restored on uninstall"
        ),
    )
    parser.add_argument(
        "--context-pack",
        action="store_true",
        help=(
            "Enable session-start context pack (Claude only, requires --with-mcp credentials): "
            "inject highlights from recent ReclaimLLM sessions in this project at session start"
        ),
    )
    parser.add_argument(
        "--start-brief",
        action="store_true",
        help=(
            "Enable the session-start layout card (Claude only, local-only, no network call): "
            "inject top-level directories, sibling repos, and the latest migration number "
            "at session start"
        ),
    )
    parser.add_argument(
        "--handoff-advisor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Claude handoff advisor suggesting the ReclaimLLM `handoff` MCP tool once a "
            "session has grown large. On by default; pass --no-handoff-advisor to disable"
        ),
    )
    parser.add_argument(
        "--image-lifecycle",
        action="store_true",
        help=(
            "Downscale oversized images (screenshots, view_image results) before they enter "
            "the transcript. Off by default; pass --image-lifecycle to enable"
        ),
    )
    parser.add_argument(
        "--image-max-dim",
        type=int,
        default=None,
        help=(
            f"Max image dimension in pixels when --image-lifecycle is enabled "
            f"(default {image_lifecycle.DEFAULT_MAX_DIM}). Images are never upscaled"
        ),
    )
    parser.add_argument(
        "--shadow-mode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Shadow mode: supported mechanisms still detect and measure savings but do not "
            "rewrite model-visible input or output. Pass --no-shadow-mode to return to "
            "enforcement"
        ),
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Merge helpers
# ---------------------------------------------------------------------------


def _resolve_binary(name: str) -> str:
    """Return absolute path of a hook binary, falling back to bare name if not found."""
    resolved = shutil.which(name)
    if resolved:
        return resolved
    candidate = Path(sys.executable).parent / name
    if candidate.exists():
        return str(candidate)
    return name


def _with_absolute_binary(
    hooks_to_inject: dict,
    binary_name: str,
    resolved: str,
    is_cursor: bool = False,
    is_copilot: bool = False,
) -> dict:
    """Return a deep copy of hooks_to_inject with bare binary name replaced by absolute path."""
    if resolved == binary_name:
        return hooks_to_inject
    resolved_command = shlex.quote(resolved)
    result = copy.deepcopy(hooks_to_inject)
    if is_cursor or is_copilot:
        for entries in result.values():
            for hook in entries:
                cmd = hook.get("command", "")
                if cmd == binary_name or cmd.startswith(binary_name + " "):
                    hook["command"] = resolved_command + cmd[len(binary_name) :]
    else:
        for entries in result.values():
            for entry in entries:
                for hook in entry.get("hooks", []):
                    cmd = hook.get("command", "")
                    if cmd == binary_name or cmd.startswith(binary_name + " "):
                        hook["command"] = resolved_command + cmd[len(binary_name) :]
    return result


def _is_rclm_command(command: str) -> bool:
    """Check if a command is an rclm hook command, regardless of path or spaces."""
    if not command:
        return False
    # More robust check that handles spaces in paths by looking for the known binary names.
    for name in [
        "rclm-claude-hooks",
        "rclm-gemini-hooks",
        "rclm-codex-hooks",
        "rclm-cursor-hooks",
        "rclm-antigravity-hooks",
        "rclm-copilot-hooks",
        "rclm-vscode-hooks",
    ]:
        if name in command:
            return True
    return False


def _command_already_present(existing_entries: list[dict], command: str, matcher: str = "") -> bool:
    """Check if a command is already registered for the given matcher."""
    for entry in existing_entries:
        if entry.get("matcher", "") != matcher:
            continue
        for hook in entry.get("hooks", []):
            if hook.get("command") == command:
                return True
    return False


def _is_rtk_entry(entry: dict) -> bool:
    for hook in entry.get("hooks", []):
        cmd = hook.get("command", "")
        if "rtk " in cmd or cmd.strip().startswith("rtk"):
            return True
    return False


def _remove_rtk_hooks(settings: dict) -> dict:
    """Remove RTK hook entries from PreToolUse since rclm-compress replaces it."""
    hooks_section = settings.get("hooks", {})
    pre_tool_entries = hooks_section.get("PreToolUse", [])
    if pre_tool_entries:
        hooks_section["PreToolUse"] = [
            entry for entry in pre_tool_entries if not _is_rtk_entry(entry)
        ]
    return settings


def _merge_settings_hooks(settings: dict, hooks_to_inject: dict) -> dict:
    """Merge hooks into a settings.json dict (Claude Code / Gemini format), replacing ALL existing rclm hooks for a matcher."""
    hooks_section: dict = settings.setdefault("hooks", {})
    for event_name, new_entries in hooks_to_inject.items():
        existing_entries: list[dict] = hooks_section.setdefault(event_name, [])

        # Drop rclm entries at a matcher this event no longer ships (e.g. a
        # past version registered PreToolUse under "Bash" and a later one
        # widened it to ""). Without this, changing a matcher across
        # versions orphans the old entry instead of replacing it — it never
        # matches the new matcher below, so it survives every reinstall as
        # a permanent duplicate. Non-rclm entries (the user's own hooks) are
        # left untouched regardless of matcher.
        current_matchers = {entry.get("matcher", "") for entry in new_entries}
        existing_entries[:] = [
            entry
            for entry in existing_entries
            if entry.get("matcher", "") in current_matchers
            or not any(_is_rclm_command(h.get("command", "")) for h in entry.get("hooks", []))
        ]

        for new_entry in new_entries:
            matcher = new_entry.get("matcher", "")
            # Assume each rclm entry has exactly one hook in the list based on definitions above.
            new_hook = new_entry.get("hooks", [{}])[0]
            new_command = new_hook.get("command", "")

            # 1. Identify all entries that contain rclm commands for this matcher
            rclm_indices = []
            for i, entry in enumerate(existing_entries):
                if entry.get("matcher", "") != matcher:
                    continue
                if any(_is_rclm_command(h.get("command", "")) for h in entry.get("hooks", [])):
                    rclm_indices.append(i)

            if rclm_indices:
                # Update the FIRST one found with the new command/path
                first_idx = rclm_indices[0]
                for hook in existing_entries[first_idx].get("hooks", []):
                    if _is_rclm_command(hook.get("command", "")):
                        hook["command"] = new_command

                # REMOVE any subsequent rclm entries for the same matcher to clean up duplicates
                for idx in reversed(rclm_indices[1:]):
                    existing_entries.pop(idx)
            else:
                # Add new if none existed
                existing_entries.append(new_entry)
    return settings


def _merge_antigravity_hooks(data: dict, hooks_to_inject: dict) -> dict:
    """Merge hooks into an Antigravity hooks.json dict.

    The file is keyed by an arbitrary hook name (not by event), so rclm owns
    exactly the _ANTIGRAVITY_HOOK_NAME key outright -- no matcher/duplicate
    scanning needed, unlike the Claude/Codex/Gemini merge above. Any other
    hook names the user has configured are left untouched.
    """
    data.update(hooks_to_inject)
    return data


def _merge_cursor_hooks(data: dict, hooks_to_inject: dict) -> dict:
    """Merge hooks into a Cursor hooks.json dict, replacing ALL existing rclm hooks for an event."""
    data.setdefault("version", 1)
    hooks_section: dict = data.setdefault("hooks", {})
    for event_name, new_entries in hooks_to_inject.items():
        existing_entries: list[dict] = hooks_section.setdefault(event_name, [])
        for new_hook in new_entries:
            new_command = new_hook.get("command", "")

            # Identify all existing rclm hooks for this event
            rclm_indices = [
                i for i, h in enumerate(existing_entries) if _is_rclm_command(h.get("command", ""))
            ]

            if rclm_indices:
                # Update the first one, including dropping failClosed/timeout
                # when a --fail-open reinstall no longer sets them.
                existing = existing_entries[rclm_indices[0]]
                for key in _CURSOR_OWNED_KEYS:
                    if key in new_hook:
                        existing[key] = new_hook[key]
                    else:
                        existing.pop(key, None)
                existing["command"] = new_command
                # Remove any duplicates
                for idx in reversed(rclm_indices[1:]):
                    existing_entries.pop(idx)
            else:
                existing_entries.append(new_hook)
    return data


def _merge_copilot_hooks(data: dict, hooks_to_inject: dict) -> dict:
    """Merge hooks into a VS Code Copilot hooks JSON dict (native format), replacing ALL existing rclm hooks for an event."""
    hooks_section: dict = data.setdefault("hooks", {})
    for event_name, new_entries in hooks_to_inject.items():
        existing_entries: list[dict] = hooks_section.setdefault(event_name, [])
        for new_hook in new_entries:
            new_command = new_hook.get("command", "")
            rclm_indices = [
                i for i, h in enumerate(existing_entries) if _is_rclm_command(h.get("command", ""))
            ]
            if rclm_indices:
                existing_entries[rclm_indices[0]]["command"] = new_command
                for idx in reversed(rclm_indices[1:]):
                    existing_entries.pop(idx)
            else:
                existing_entries.append(new_hook)
    return data


# ---------------------------------------------------------------------------
# Per-provider install helpers
# ---------------------------------------------------------------------------


_STATUSLINE_REFRESH_INTERVAL_S = 5


def _command_belongs_to_rclm(command: str) -> bool:
    """Return True if a statusLine/hook command invokes an rclm-* binary.

    Checks the basename of the first token rather than a literal string prefix on
    the full command, since _resolve_binary may return an absolute path (e.g.
    /home/user/.venv/bin/rclm-claude-statusline) when the binary is found on PATH.
    """
    first_token = command.strip().split(maxsplit=1)[0] if command.strip() else ""
    return Path(first_token).name.startswith("rclm-")


def _apply_statusline(settings: dict) -> None:
    """Write the rclm statusLine, backing up and preserving any existing non-rclm one."""
    existing = settings.get("statusLine")
    if isinstance(existing, dict) and not _command_belongs_to_rclm(existing.get("command", "")):
        _config.patch(statusline_backup=existing)
        print(
            "Warning: replacing your existing Claude Code statusLine with the rclm statusline "
            "(backed up; restored automatically by rclm-hooks-uninstall).",
            file=sys.stderr,
        )
    settings["statusLine"] = {
        "type": "command",
        "command": shlex.quote(_resolve_binary("rclm-claude-statusline")),
        "padding": 0,
        "refreshInterval": _STATUSLINE_REFRESH_INTERVAL_S,
    }


def _install_claude(
    use_global: bool, compress_enabled: bool, statusline_enabled: bool = True
) -> None:
    path = (
        Path.home() / ".claude" / "settings.json"
        if use_global
        else Path(".claude") / "settings.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    binary = _resolve_binary("rclm-claude-hooks")
    hooks = _with_absolute_binary(_CLAUDE_HOOKS_TO_INJECT, "rclm-claude-hooks", binary)

    settings = _load_json(path)
    if compress_enabled:
        _remove_rtk_hooks(settings)
    _merge_settings_hooks(settings, hooks)
    if statusline_enabled:
        _apply_statusline(settings)
    _write_json(path, settings)
    print(f"rclm hooks installed into {path}")


def _install_gemini(use_global: bool) -> None:
    path = (
        Path.home() / ".gemini" / "settings.json"
        if use_global
        else Path(".gemini") / "settings.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    binary = _resolve_binary("rclm-gemini-hooks")
    hooks = _with_absolute_binary(_GEMINI_HOOKS_TO_INJECT, "rclm-gemini-hooks", binary)

    settings = _load_json(path)
    _merge_settings_hooks(settings, hooks)
    _write_json(path, settings)
    print(f"rclm hooks installed into {path}")


_CODEX_DEFAULT_STATUSLINE: list[str] = [
    "model-with-reasoning",
    "current-dir",
    "git-branch",
    "context-used",
    "context-remaining",
    "five-hour-limit",
    "weekly-limit",
]


def _apply_codex_statusline(config_path: Path) -> None:
    """Configure or update Codex's native TUI status_line in config.toml."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    existing = config_path.read_text(encoding="utf-8") if config_path.exists() else ""

    lines = existing.splitlines(keepends=True)
    tui_start = -1
    for i, line in enumerate(lines):
        if line.strip() == "[tui]":
            tui_start = i
            break

    saved_config = _config.load()
    existing_backup = saved_config.get("codex_statusline_backup")

    if tui_start == -1:
        if existing_backup is None:
            _config.patch(
                codex_statusline_backup={
                    "status_line": None,
                    "created_tui": True,
                    "added_colors": True,
                }
            )
        block = (
            "\n[tui]\n"
            f"status_line = {json.dumps(_CODEX_DEFAULT_STATUSLINE)}\n"
            "status_line_use_colors = true\n"
        )
        if existing and not existing.endswith("\n"):
            block = "\n" + block
        config_path.write_text(existing + block, encoding="utf-8")
        print(f"Codex statusline configured in {config_path}")
        return

    tui_end = len(lines)
    for i in range(tui_start + 1, len(lines)):
        if lines[i].strip().startswith("["):
            tui_end = i
            break

    tui_lines = lines[tui_start:tui_end]
    tui_text = "".join(tui_lines)

    m = re.search(r"(status_line\s*=\s*(?:\[[^\]]*\]|null|false))", tui_text, re.DOTALL)
    if m:
        full_match = m.group(1)
        raw_val = full_match.split("=", 1)[1].strip()
        clean = "\n".join(item_line.split("#")[0].strip() for item_line in raw_val.splitlines())
        clean = re.sub(r",\s*\]", "]", clean)
        try:
            current_items = json.loads(clean) if clean.startswith("[") else []
        except Exception:
            current_items = []

        model_present = any(item in current_items for item in ("model", "model-with-reasoning"))
        dir_present = any(item in current_items for item in ("current-dir", "project-root"))
        git_present = "git-branch" in current_items
        ctx_used_present = "context-used" in current_items
        ctx_rem_present = "context-remaining" in current_items
        five_hr_present = "five-hour-limit" in current_items
        wk_present = "weekly-limit" in current_items

        missing = []
        if not model_present:
            missing.append("model-with-reasoning")
        if not dir_present:
            missing.append("current-dir")
        if not git_present:
            missing.append("git-branch")
        if not ctx_used_present:
            missing.append("context-used")
        if not ctx_rem_present:
            missing.append("context-remaining")
        if not five_hr_present:
            missing.append("five-hour-limit")
        if not wk_present:
            missing.append("weekly-limit")

        if not missing:
            print(f"Codex statusline already configured in {config_path}")
            return

        added_colors = "status_line_use_colors" not in tui_text
        new_items = list(current_items) + missing
        new_status_line = f"status_line = {json.dumps(new_items)}"
        new_tui_text = tui_text.replace(full_match, new_status_line, 1)
        if added_colors:
            new_tui_text = new_tui_text.rstrip() + "\nstatus_line_use_colors = true\n"

        if existing_backup is None:
            _config.patch(
                codex_statusline_backup={
                    "status_line": raw_val,
                    "created_tui": False,
                    "added_colors": added_colors,
                }
            )

        new_content = "".join(lines[:tui_start]) + new_tui_text + "".join(lines[tui_end:])
        config_path.write_text(new_content, encoding="utf-8")
        print(f"Codex statusline updated in {config_path}")
    else:
        added_colors = "status_line_use_colors" not in tui_text
        if existing_backup is None:
            _config.patch(
                codex_statusline_backup={
                    "status_line": None,
                    "created_tui": False,
                    "added_colors": added_colors,
                }
            )
        insertion = f"status_line = {json.dumps(_CODEX_DEFAULT_STATUSLINE)}\n"
        if added_colors:
            insertion += "status_line_use_colors = true\n"
        lines.insert(tui_start + 1, insertion)
        config_path.write_text("".join(lines), encoding="utf-8")
        print(f"Codex statusline configured in {config_path}")


def _install_codex(use_global: bool, statusline_enabled: bool = True) -> None:
    path = Path.home() / ".codex" / "hooks.json" if use_global else Path(".codex") / "hooks.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    binary = _resolve_binary("rclm-codex-hooks")
    hooks = _with_absolute_binary(_CODEX_HOOKS_TO_INJECT, "rclm-codex-hooks", binary)

    data = _load_json(path)
    _merge_settings_hooks(data, hooks)
    _write_json(path, data)
    print(f"rclm hooks installed into {path}")

    if statusline_enabled:
        config_path = (
            Path.home() / ".codex" / "config.toml" if use_global else Path(".codex") / "config.toml"
        )
        _apply_codex_statusline(config_path)


def _cursor_hooks_with_failure_mode(hooks: dict, fail_closed: bool) -> dict:
    """Return a copy of Cursor hooks with failClosed/timeout set on the gated events."""
    result = copy.deepcopy(hooks)
    if not fail_closed:
        return result
    for event_name in CURSOR_FAIL_CLOSED_EVENTS:
        for hook in result.get(event_name, []):
            hook["failClosed"] = True
            hook["timeout"] = _CURSOR_FAIL_CLOSED_TIMEOUT_S
    return result


def _install_grok(use_global: bool) -> None:
    """Register native Grok hooks and stop Grok from loading Cursor hook entries."""
    from rclm.hooks.grok_support import (
        disable_cursor_hook_scan,
        enable_cursor_hook_entries,
        grok_home,
        native_hooks_document,
    )

    hooks_dir = grok_home() / "hooks" if use_global else Path(".grok") / "hooks"
    path = hooks_dir / "rclm.json"
    binary = _resolve_binary("rclm-claude-hooks")
    document = native_hooks_document(binary)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = _load_json(path)
        merged = _merge_grok_hooks(existing, document)
        _write_json(path, merged)
    except OSError:
        if use_global:
            enable_cursor_hook_entries(grok_home() / "config.toml")
            print(
                "rclm could not write native Grok hooks; enabled Cursor hook entries instead.",
                file=sys.stderr,
            )
            return
        raise
    print(f"rclm hooks installed into {path}")
    if use_global:
        disable_cursor_hook_scan(grok_home() / "config.toml")
        print(f"Grok Cursor hook scan disabled in {grok_home() / 'config.toml'}")


def _merge_grok_hooks(existing: dict, document: dict) -> dict:
    """Replace rclm Grok hook entries and keep any other hooks in the same file."""
    hooks = existing.get("hooks")
    if not isinstance(hooks, dict):
        hooks = {}
        existing["hooks"] = hooks
    for event, entries in document.get("hooks", {}).items():
        current = hooks.get(event)
        kept = []
        if isinstance(current, list):
            for entry in current:
                if not isinstance(entry, dict):
                    kept.append(entry)
                    continue
                commands = [
                    str(hook.get("command", ""))
                    for hook in entry.get("hooks", [])
                    if isinstance(hook, dict)
                ]
                if commands and all(_is_rclm_command(command) for command in commands):
                    continue
                kept.append(entry)
        hooks[event] = kept + list(entries)
    return existing


def _install_cursor(use_global: bool, *, fail_closed: bool = True) -> None:
    path = Path.home() / ".cursor" / "hooks.json" if use_global else Path(".cursor") / "hooks.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    binary = _resolve_binary("rclm-cursor-hooks")
    hooks = _cursor_hooks_with_failure_mode(
        _with_absolute_binary(_CURSOR_HOOKS_TO_INJECT, "rclm-cursor-hooks", binary, is_cursor=True),
        fail_closed,
    )

    data = _load_json(path)
    _merge_cursor_hooks(data, hooks)
    _write_json(path, data)
    print(f"rclm hooks installed into {path}")


def _install_antigravity(use_global: bool) -> None:
    # ~/.gemini/config/ is the customization root directory's global location
    # (see ~/.gemini/antigravity-cli/builtin/skills/agy-customizations/docs/
    # json_configs.md); .agents/ is its per-workspace equivalent. hooks.json
    # follows the same root, same as skills.json/plugins.json.
    path = (
        Path.home() / ".gemini" / "config" / "hooks.json"
        if use_global
        else Path(".agents") / "hooks.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    binary_name = "rclm-antigravity-hooks"
    binary = _resolve_binary(binary_name)
    binary_command = shlex.quote(binary)
    hooks = copy.deepcopy(_ANTIGRAVITY_HOOKS_TO_INJECT)
    if binary != binary_name:
        for entries in hooks[_ANTIGRAVITY_HOOK_NAME].values():
            for item in entries:
                if "hooks" in item:
                    for hook in item["hooks"]:
                        cmd = hook.get("command", "")
                        if cmd == binary_name or cmd.startswith(binary_name + " "):
                            hook["command"] = binary_command + cmd[len(binary_name) :]
                else:
                    cmd = item.get("command", "")
                    if cmd == binary_name or cmd.startswith(binary_name + " "):
                        item["command"] = binary_command + cmd[len(binary_name) :]

    data = _load_json(path)
    _merge_antigravity_hooks(data, hooks)
    _write_json(path, data)
    print(f"rclm hooks installed into {path}")


def _install_openclaw(use_global: bool) -> None:
    if not use_global:
        print(
            "Warning: OpenClaw plugin hooks are installed globally; ignoring --local for OpenClaw.",
            file=sys.stderr,
        )
    from rclm.hooks.openclaw_plugin import install_plugin

    path = install_plugin(use_global=True)
    print(f"rclm OpenClaw plugin installed into {path}")


def _install_copilot(use_global: bool) -> None:
    path = (
        Path.home() / ".copilot" / "hooks" / "rclm.json"
        if use_global
        else Path(".github") / "hooks" / "rclm.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    binary = _resolve_binary("rclm-copilot-hooks")
    hooks = _with_absolute_binary(
        _COPILOT_HOOKS_TO_INJECT, "rclm-copilot-hooks", binary, is_copilot=True
    )

    data = _load_json(path)
    _merge_copilot_hooks(data, hooks)
    _write_json(path, data)
    print(f"rclm hooks installed into {path}")


# ---------------------------------------------------------------------------
# JSON I/O helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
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
    temporary = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    os.replace(temporary, path)
    os.chmod(path, 0o600)


def _merge_unique(existing: object, additions: list[str]) -> list[str]:
    values: list[str] = []
    if isinstance(existing, list):
        values.extend(str(item).strip() for item in existing if str(item).strip())
    for item in additions:
        value = str(item).strip()
        if value and value not in values:
            values.append(value)
    return values


def _redaction_config_with_folder_filters(
    saved: dict,
    *,
    include_folders: list[str],
    exclude_folders: list[str],
) -> dict | None:
    if not include_folders and not exclude_folders:
        return None
    current = saved.get("redaction") if isinstance(saved.get("redaction"), dict) else {}
    redaction = dict(current)
    if include_folders:
        redaction["include_folders"] = _merge_unique(
            redaction.get("include_folders"),
            include_folders,
        )
    if exclude_folders:
        redaction["exclude_folders"] = _merge_unique(
            redaction.get("exclude_folders"),
            exclude_folders,
        )
    return redaction


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_flags()
    if args.repair:
        print("Repairing ReclaimLLM hooks and device enrollment…")

    # Determine which providers to install. openclaw is opt-in only
    # (--openclaw) for both --local and global default installs.
    providers = [
        p
        for p in (
            "claude",
            "gemini",
            "codex",
            "cursor",
            "grok",
            "openclaw",
            "antigravity",
            "copilot",
        )
        if getattr(args, p) or (p == "copilot" and getattr(args, "vscode", False))
    ]
    if not providers:
        providers = ["claude", "gemini", "codex", "cursor", "antigravity", "copilot"]
        from rclm.hooks.grok_support import grok_cli_detected

        if grok_cli_detected():
            providers.append("grok")
    elif args.cursor and not args.grok:
        from rclm.hooks.grok_support import grok_cli_detected

        if grok_cli_detected():
            providers.append("grok")

    use_global = not args.local

    # Resolve credentials.
    saved = _config.load()
    api_key: str | None = args.api_key or saved.get("api_key")
    server_url: str = args.server_url or saved.get("server_url") or DEFAULT_BACKEND_SERVER_URL

    if not api_key:
        api_key = auth.wait_for_api_key_via_browser(DEFAULT_FRONTEND_URL)
        if not api_key:
            sys.exit(1)

    server_url = server_url.replace('"', "").replace("'", "").strip()
    api_key = api_key.replace('"', "").replace("'", "").strip()

    saved_compression = _config.compression_config(saved)
    compress_enabled = args.compress if args.compress is not None else saved_compression["enabled"]
    previous_local_dlp = bool(saved["dlp"]) if "dlp" in saved else _config.DEFAULT_DLP_ENABLED
    dlp_enabled = args.dlp if args.dlp is not None else previous_local_dlp
    # Org dlp_required may override local; still persist the local choice.
    if (
        isinstance(saved.get("org_hook_policy"), dict)
        and saved["org_hook_policy"].get("dlp_required")
        and args.dlp is False
    ):
        print("DLP is required by your organization (local --no-dlp overridden at runtime).")
    cursor_fail_closed = (
        args.fail_closed
        if args.fail_closed is not None
        else bool(saved.get("cursor_fail_closed", True))
    )
    brevity_enabled = args.brevity or saved.get("brevity", False)
    loop_breaker_enabled = (
        args.loop_breaker if args.loop_breaker is not None else saved.get("loop_breaker", True)
    )
    read_cache_enabled = (
        args.read_cache if args.read_cache is not None else saved.get("read_cache", True)
    )
    statusline_enabled = (
        args.statusline if args.statusline is not None else saved.get("statusline", True)
    )
    context_pack_enabled = args.context_pack or saved.get("context_pack", False)
    start_brief_enabled = args.start_brief or saved.get("start_brief", False)
    handoff_advisor_enabled = (
        args.handoff_advisor
        if args.handoff_advisor is not None
        else saved.get("handoff_advisor", True)
    )
    handoff_advisor_token_threshold = saved.get(
        TOKEN_THRESHOLD_KEY,
        DEFAULT_TOKEN_THRESHOLD,
    )
    handoff_advisor_tool_call_threshold = saved.get(
        TOOL_CALL_THRESHOLD_KEY,
        DEFAULT_TOOL_CALL_THRESHOLD,
    )
    shadow_mode_enabled = (
        args.shadow_mode if args.shadow_mode is not None else saved.get("shadow_mode", False)
    )
    image_lifecycle_enabled = args.image_lifecycle or saved.get("image_lifecycle", False)
    image_max_dim = (
        args.image_max_dim
        if args.image_max_dim is not None
        else saved.get("image_max_dim", image_lifecycle.DEFAULT_MAX_DIM)
    )
    dedupe_enabled = args.dedupe if args.dedupe is not None else saved_compression["dedupe"]
    redaction_config = _redaction_config_with_folder_filters(
        saved,
        include_folders=args.include_folder,
        exclude_folders=args.exclude_folder,
    )
    config_extra = {
        "compression": {
            **saved_compression,
            "enabled": compress_enabled,
            "dedupe": dedupe_enabled,
        },
        "dlp": dlp_enabled,
        "cursor_fail_closed": cursor_fail_closed,
        "brevity": brevity_enabled,
        "loop_breaker": loop_breaker_enabled,
        "read_cache": read_cache_enabled,
        "statusline": statusline_enabled,
        "context_pack": context_pack_enabled,
        "start_brief": start_brief_enabled,
        "handoff_advisor": handoff_advisor_enabled,
        TOKEN_THRESHOLD_KEY: handoff_advisor_token_threshold,
        TOOL_CALL_THRESHOLD_KEY: handoff_advisor_tool_call_threshold,
        "shadow_mode": shadow_mode_enabled,
        "image_lifecycle": image_lifecycle_enabled,
        "image_max_dim": image_max_dim,
    }
    if redaction_config is not None:
        config_extra["redaction"] = redaction_config
    if args.dlp is not None and bool(args.dlp) != previous_local_dlp:
        from datetime import datetime, timezone

        pending = list(saved.get("pending_events") or [])
        pending.append(
            {
                "type": "dlp_toggled",
                "from": previous_local_dlp,
                "to": bool(args.dlp),
                "at": datetime.now(timezone.utc)
                .replace(microsecond=0)
                .isoformat()
                .replace("+00:00", "Z"),
            }
        )
        config_extra["pending_events"] = pending
    _config.save(
        server_url,
        api_key,
        **config_extra,
    )
    try:
        from rclm import _device

        _device.ensure_device_id()
    except Exception:
        pass

    try:
        from rclm.hooks.redaction import sync_remote_settings

        if sync_remote_settings(server_url=server_url, api_key=api_key):
            print("rclm redaction settings synced")
    except Exception:
        pass  # Never let redaction settings sync disrupt hook installation.

    for provider in providers:
        try:
            if provider == "claude":
                _install_claude(use_global, compress_enabled, statusline_enabled)
            elif provider == "gemini":
                _install_gemini(use_global)
            elif provider == "codex":
                _install_codex(use_global, statusline_enabled=statusline_enabled)
            elif provider == "cursor":
                _install_cursor(use_global, fail_closed=cursor_fail_closed)
            elif provider == "grok":
                _install_grok(use_global)
            elif provider == "openclaw":
                _install_openclaw(use_global)
            elif provider == "antigravity":
                _install_antigravity(use_global)
            elif provider == "copilot":
                _install_copilot(use_global)
        except Exception as exc:
            print(f"Warning: {provider} hook installation failed: {exc}", file=sys.stderr)

    if args.with_mcp:
        try:
            from rclm.mcp_install import install_mcp

            install_mcp(use_global=use_global, providers=providers)
        except Exception as exc:
            print(
                f"Warning: MCP install failed ({exc}). Hooks were installed.",
                file=sys.stderr,
            )

    from rclm.git_worker import provision

    provision()

    # Best-effort coverage check-in (always on --repair; otherwise when device exists).
    try:
        from rclm.hooks import checkin

        checkin.maybe_checkin(force=bool(args.repair))
        if args.repair:
            print("Device check-in sent (or skipped if offline).")
    except Exception:
        pass

    # Heartbeat timer: --heartbeat or org_hook_policy.heartbeat_required.
    try:
        policy = _config.load().get("org_hook_policy")
        org_requires = isinstance(policy, dict) and bool(policy.get("heartbeat_required"))
        if args.heartbeat or org_requires:
            from rclm import heartbeat as heartbeat_mod

            heartbeat_mod.install_timer()
            print("Coverage heartbeat timer installed.")
    except Exception as exc:
        print(f"Warning: heartbeat timer install failed: {exc}", file=sys.stderr)

    # Offer to sync existing sessions from all installed providers.
    try:
        from rclm.hooks.historical_sync import prompt_and_run_sync

        prompt_and_run_sync(providers, resync=True)
    except Exception:
        pass  # Never let sync failure disrupt the install.
