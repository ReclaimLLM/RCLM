"""Offline tests for the live-suite harness (always run; no real CLIs)."""

import json

from rclm.hooks import installer

from .harness import (
    ERR,
    MISSING,
    OK,
    UNFINISHED,
    configured_binary,
    event_status,
    events_in,
    missing_from_config,
    parse_hook_runs,
)


def test_parse_hook_runs_pairs_starts_and_ends_across_files_and_window(tmp_path):
    live, claimed = tmp_path / "hook_runs.log", tmp_path / "hook_runs.log.claimed"
    claimed.write_text("S\tclaude\tStop\told\t100.000\nE\tclaude\tStop\told\t100.100\tok\n")
    live.write_text(
        "S\tclaude\tSessionStart\ta\t200.000\n"
        "E\tclaude\tSessionStart\ta\t200.100\tok\n"
        "S\tclaude\tPreToolUse\tb\t201.000\n"
        "E\tclaude\tPreToolUse\tb\t201.100\terr\n"
        "S\tclaude\tStop\tc\t202.000\n"
        "garbage line\n"
    )

    runs = parse_hook_runs([live, claimed, tmp_path / "absent.log"], since=150.0)

    assert event_status(runs, "claude", "SessionStart") == OK
    assert event_status(runs, "claude", "PreToolUse") == ERR
    assert event_status(runs, "claude", "Stop") == UNFINISHED  # old ok run is outside window
    assert event_status(runs, "claude", "SessionEnd") == MISSING


def test_events_in_reads_installer_dicts():
    assert {"SessionStart", "SubagentStop", "PostToolUseFailure"} <= events_in(
        installer._CLAUDE_HOOKS_TO_INJECT
    )
    assert "PreInvocation" in events_in(installer._ANTIGRAVITY_HOOKS_TO_INJECT)
    assert "sessionStart" in events_in(installer._CURSOR_HOOKS_TO_INJECT)


def test_config_helpers_handle_absolute_and_quoted_commands(tmp_path):
    exe = tmp_path / "bin dir" / "rclm-claude-hooks"
    exe.parent.mkdir()
    exe.write_text("#!/usr/bin/env python3\n")
    cfg = tmp_path / "settings.json"
    quoted = f"'{exe}'"
    cfg.write_text(json.dumps({"hooks": {"Stop": [{"command": f"{quoted} Stop"}]}}))

    assert missing_from_config(cfg, "rclm-claude-hooks", {"Stop", "SessionEnd"}) == {"SessionEnd"}
    # Exact event tokens only: a prefix of an installed event does not count.
    assert missing_from_config(cfg, "rclm-claude-hooks", {"Sto"}) == {"Sto"}
    assert configured_binary(cfg, "rclm-claude-hooks") is not None
