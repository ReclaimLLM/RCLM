"""Tests for rclm.hooks.installer."""

import json
from pathlib import Path

import pytest

from rclm import _config, auth
from rclm.hooks import installer

# ---------------------------------------------------------------------------
# Codex hook registration
# ---------------------------------------------------------------------------


def test_codex_pre_and_post_tool_use_matchers_are_unrestricted():
    """Guard against silently narrowing back to "Bash" — codex_handler.py's
    MCP image-lifecycle measurement branch depends on Codex actually firing
    these hooks for non-Bash tool calls, confirmed empirically only when the
    matcher is unrestricted."""
    assert installer._CODEX_HOOKS_TO_INJECT["PreToolUse"][0]["matcher"] == ""
    assert installer._CODEX_HOOKS_TO_INJECT["PostToolUse"][0]["matcher"] == ""


@pytest.mark.parametrize(
    ("flag", "expected"),
    [("--dlp", True), ("--no-dlp", False)],
)
def test_dlp_flag_can_be_enabled_and_disabled(monkeypatch, flag, expected):
    monkeypatch.setattr("sys.argv", ["rclm-hooks-install", flag])
    assert installer._parse_flags().dlp is expected


def test_dlp_flag_is_unspecified_by_default(monkeypatch):
    monkeypatch.setattr("sys.argv", ["rclm-hooks-install"])
    assert installer._parse_flags().dlp is None


def test_no_dlp_overrides_saved_enabled_setting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--dlp")
    assert _config.load()["dlp"] is True

    _run_install(monkeypatch, tmp_path, "--no-dlp")

    assert _config.load()["dlp"] is False


def test_dlp_is_enabled_on_fresh_install(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    _run_install(monkeypatch, tmp_path)

    assert _config.load()["dlp"] is True


def test_saved_no_dlp_choice_survives_reinstall(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--no-dlp")
    assert _config.load()["dlp"] is False

    _run_install(monkeypatch, tmp_path)

    assert _config.load()["dlp"] is False


def test_stale_matcher_from_older_install_is_replaced_not_duplicated(tmp_path, monkeypatch):
    """A hooks.json written by a pre-"" version (matcher: "Bash") must be
    migrated in place on reinstall, not left as an orphaned duplicate
    alongside the new matcher: "" entry."""
    monkeypatch.chdir(tmp_path)
    hooks_path = tmp_path / ".codex" / "hooks.json"
    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    hooks_path.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [
                                {"type": "command", "command": "rclm-codex-hooks PreToolUse"}
                            ],
                        }
                    ],
                    "PostToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [
                                {"type": "command", "command": "rclm-codex-hooks PostToolUse"}
                            ],
                        }
                    ],
                }
            }
        )
    )

    _run_install(monkeypatch, tmp_path)

    hooks = _read_settings(hooks_path)
    for event in ("PreToolUse", "PostToolUse"):
        entries = hooks["hooks"][event]
        assert len(entries) == 1, f"Expected exactly 1 {event} entry, got {len(entries)}: {entries}"
        assert entries[0]["matcher"] == ""
        assert f"rclm-codex-hooks {event}" in entries[0]["hooks"][0]["command"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_install(
    monkeypatch, tmp_path, *extra_args, api_key="test-key", server_url="http://test.example.com"
):
    """Call installer.main() with credentials pre-supplied and config path isolated."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "rclm-hooks-install",
            "--local",
            f"--api-key={api_key}",
            f"--server-url={server_url}",
            *extra_args,
        ],
    )
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    installer.main()


def _read_settings(path: Path) -> dict:
    return json.loads(path.read_text())


def _hook_commands_for_event(settings: dict, event: str) -> list[str]:
    commands = []
    for entry in settings.get("hooks", {}).get(event, []):
        for hook in entry.get("hooks", []):
            commands.append(hook.get("command", ""))
    return commands


@pytest.fixture(autouse=True)
def _isolate_home(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("rclm.hooks.grok_support.grok_cli_detected", lambda: False)


# ---------------------------------------------------------------------------
# Basic install (Claude Code)
# ---------------------------------------------------------------------------


def test_creates_new_settings_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path)

    settings_path = tmp_path / ".claude" / "settings.json"
    assert settings_path.exists()
    settings = _read_settings(settings_path)
    assert "hooks" in settings
    for event in installer._CLAUDE_HOOKS_TO_INJECT:
        assert event in settings["hooks"]


def test_all_expected_events_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path)

    settings = _read_settings(tmp_path / ".claude" / "settings.json")
    expected = {
        "SessionStart",
        "SessionEnd",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "UserPromptSubmit",
        "Stop",
        "SubagentStop",
    }
    assert set(settings["hooks"].keys()) == expected


def test_commands_are_clean_without_credential_prefix(tmp_path, monkeypatch):
    """Hook commands must not embed credentials — those live in the config file."""
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, api_key="sk-secret")

    settings = _read_settings(tmp_path / ".claude" / "settings.json")
    for event in installer._CLAUDE_HOOKS_TO_INJECT:
        for cmd in _hook_commands_for_event(settings, event):
            assert "sk-secret" not in cmd
            assert "RECLAIMLLM" not in cmd


def test_merges_into_existing_settings_without_overwriting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    existing = {
        "someOtherKey": "value",
        "hooks": {"MyCustomHook": [{"hooks": [{"type": "command", "command": "my-tool"}]}]},
    }
    settings_path = tmp_path / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(existing))

    _run_install(monkeypatch, tmp_path)

    settings = _read_settings(settings_path)
    assert settings["someOtherKey"] == "value"
    assert "MyCustomHook" in settings["hooks"]
    assert "SessionStart" in settings["hooks"]


def test_idempotent_running_twice_does_not_duplicate_hooks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)
    _run_install(monkeypatch, tmp_path)
    _run_install(monkeypatch, tmp_path)

    settings = _read_settings(tmp_path / ".claude" / "settings.json")
    for event, entries in installer._CLAUDE_HOOKS_TO_INJECT.items():
        for entry in entries:
            matcher = entry.get("matcher", "")
            for hook in entry.get("hooks", []):
                command = hook["command"]
                count = sum(
                    1
                    for e in settings["hooks"].get(event, [])
                    if e.get("matcher", "") == matcher
                    for h in e.get("hooks", [])
                    if h.get("command") == command
                )
                assert count == 1, (
                    f"Expected exactly 1 entry for '{command}' (matcher={matcher!r}), got {count}"
                )


def test_handles_invalid_json_in_existing_settings(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    settings_path = tmp_path / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text("THIS IS NOT JSON")

    _run_install(monkeypatch, tmp_path)

    settings = _read_settings(settings_path)
    assert "hooks" in settings
    assert "Warning" in capsys.readouterr().err


def test_global_flag_targets_home_dot_claude(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "rclm-hooks-install",
            "--api-key=test-key",
        ],
    )
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")

    installer.main()

    assert (tmp_path / ".claude" / "settings.json").exists()


# ---------------------------------------------------------------------------
# Config file persistence
# ---------------------------------------------------------------------------


def test_credentials_saved_to_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, api_key="sk-save-me", server_url="http://saved-server.com")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["api_key"] == "sk-save-me"
    assert config["server_url"] == "http://saved-server.com"


def test_include_folder_flag_saves_to_redaction_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    _run_install(monkeypatch, tmp_path, "--include-folder=/work/reclaim")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["redaction"]["include_folders"] == ["/work/reclaim"]


def test_include_folder_flag_can_be_repeated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    _run_install(
        monkeypatch,
        tmp_path,
        "--include-folder=/work/reclaim",
        "--include-folder=/work/other",
    )

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["redaction"]["include_folders"] == ["/work/reclaim", "/work/other"]


def test_folder_filter_flags_preserve_existing_redaction_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    _config.patch(
        redaction={
            "enabled": False,
            "remote_substitutions": {"remote": "[REMOTE]"},
            "local_substitutions": {"local": "[LOCAL]"},
            "include_folders": ["/existing/include"],
            "exclude_folders": ["/existing/exclude"],
            "last_sync": "2026-04-27T10:00:00Z",
        }
    )

    _run_install(
        monkeypatch,
        tmp_path,
        "--include-folder=/new/include",
        "--exclude-folder=/new/exclude",
    )

    redaction = json.loads(config_path.read_text())["redaction"]
    assert redaction == {
        "enabled": False,
        "remote_substitutions": {"remote": "[REMOTE]"},
        "local_substitutions": {"local": "[LOCAL]"},
        "include_folders": ["/existing/include", "/new/include"],
        "exclude_folders": ["**/.codex/memories/", "/existing/exclude", "/new/exclude"],
        "last_sync": "2026-04-27T10:00:00Z",
    }


def test_saved_config_used_when_no_flags_provided(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # First install saves credentials.
    _run_install(monkeypatch, tmp_path, api_key="sk-saved", server_url="http://saved.com")

    # Second install with no --api-key flag reuses saved config.
    monkeypatch.setattr("sys.argv", ["rclm-hooks-install"])
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    installer.main()  # must not exit(1)

    settings = _read_settings(tmp_path / ".claude" / "settings.json")
    assert "SessionStart" in settings["hooks"]


def test_with_mcp_reuses_saved_api_key_without_browser_prompt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    _config.save("http://saved.com", "sk-saved")
    monkeypatch.setattr(
        "sys.argv",
        [
            "rclm-hooks-install",
            "--local",
            "--with-mcp",
        ],
    )
    monkeypatch.setattr(
        auth,
        "wait_for_api_key_via_browser",
        lambda _url: pytest.fail("browser API-key flow should not run"),
    )
    monkeypatch.setattr("rclm.mcp_install._resolve_binary", lambda: "/bin/rclm-mcp")

    installer.main()

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["api_key"] == "sk-saved"
    assert config["server_url"] == "http://saved.com"
    assert (tmp_path / ".codex" / "config.toml").exists()


# ---------------------------------------------------------------------------
# Missing credentials
# ---------------------------------------------------------------------------


def test_missing_api_key_exits_1_and_shows_setup_url(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["rclm-hooks-install"])
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    # Patch browser flow to return None immediately (simulates user cancelling).
    monkeypatch.setattr(auth, "wait_for_api_key_via_browser", lambda server_url: None)

    with pytest.raises(SystemExit) as exc_info:
        installer.main()

    assert exc_info.value.code == 1


def test_missing_api_key_does_not_write_settings_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["rclm-hooks-install"])
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(auth, "wait_for_api_key_via_browser", lambda server_url: None)

    with pytest.raises(SystemExit):
        installer.main()

    assert not (tmp_path / ".claude" / "settings.json").exists()


# ---------------------------------------------------------------------------
# Gemini CLI
# ---------------------------------------------------------------------------


def test_gemini_flag_writes_to_gemini_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--gemini")

    assert (tmp_path / ".gemini" / "settings.json").exists()
    assert not (tmp_path / ".claude" / "settings.json").exists()


def test_gemini_all_expected_events_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--gemini")

    settings = _read_settings(tmp_path / ".gemini" / "settings.json")
    expected = {"SessionStart", "BeforeAgent", "AfterAgent", "AfterTool", "SessionEnd"}
    assert set(settings["hooks"].keys()) == expected


def test_gemini_global_flag_targets_home_dot_gemini(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "rclm-hooks-install",
            "--gemini",
            "--api-key=sk-gemini",
        ],
    )
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")

    installer.main()

    assert (tmp_path / ".gemini" / "settings.json").exists()
    assert not (tmp_path / ".claude" / "settings.json").exists()


def test_openclaw_flag_installs_only_openclaw(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    installed: list[bool] = []

    def fake_install_openclaw(use_global: bool) -> None:
        installed.append(use_global)

    monkeypatch.setattr(installer, "_install_openclaw", fake_install_openclaw)
    _run_install(monkeypatch, tmp_path, "--openclaw")

    assert installed == [False]
    assert not (tmp_path / ".claude" / "settings.json").exists()
    assert not (tmp_path / ".gemini" / "settings.json").exists()
    assert not (tmp_path / ".codex" / "hooks.json").exists()


def test_antigravity_flag_installs_only_antigravity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    installed: list[bool] = []

    def fake_install_antigravity(use_global: bool) -> None:
        installed.append(use_global)

    monkeypatch.setattr(installer, "_install_antigravity", fake_install_antigravity)
    _run_install(monkeypatch, tmp_path, "--antigravity")

    assert installed == [False]
    assert not (tmp_path / ".claude" / "settings.json").exists()
    assert not (tmp_path / ".gemini" / "settings.json").exists()
    assert not (tmp_path / ".codex" / "hooks.json").exists()


def test_antigravity_local_writes_expected_hook_shape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)

    _run_install(monkeypatch, tmp_path, "--antigravity")

    hooks_path = tmp_path / ".agents" / "hooks.json"
    data = _read_settings(hooks_path)
    assert data == installer._ANTIGRAVITY_HOOKS_TO_INJECT
    assert "Stop" in data["rclm-antigravity-hooks"]
    assert "PreInvocation" in data["rclm-antigravity-hooks"]
    assert "PostInvocation" in data["rclm-antigravity-hooks"]
    assert "PreToolUse" in data["rclm-antigravity-hooks"]
    assert "PostToolUse" in data["rclm-antigravity-hooks"]
    assert not (tmp_path / ".gemini").exists()


def test_antigravity_global_writes_to_gemini_config_dir(tmp_path, monkeypatch):
    """~/.gemini/config/ is the customization root directory's global
    location (skills.json/plugins.json/hooks.json all live there); .agents/
    is its per-workspace equivalent, used only with --local."""
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)
    monkeypatch.setattr(
        "sys.argv",
        [
            "rclm-hooks-install",
            "--antigravity",
            "--api-key=test-key",
            "--server-url=http://test.example.com",
        ],
    )
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")

    installer.main()

    hooks_path = tmp_path / ".gemini" / "config" / "hooks.json"
    data = _read_settings(hooks_path)
    assert data == installer._ANTIGRAVITY_HOOKS_TO_INJECT
    assert not (tmp_path / ".agents").exists()


def test_antigravity_merge_preserves_other_hook_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)
    hooks_path = tmp_path / ".agents" / "hooks.json"
    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    hooks_path.write_text(
        json.dumps({"my-linter-hook": {"PostToolUse": [{"hooks": [{"command": "./lint.sh"}]}]}})
    )

    _run_install(monkeypatch, tmp_path, "--antigravity")

    data = _read_settings(hooks_path)
    assert data["my-linter-hook"] == {"PostToolUse": [{"hooks": [{"command": "./lint.sh"}]}]}
    assert "rclm-antigravity-hooks" in data


def test_antigravity_idempotent_running_twice(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)

    _run_install(monkeypatch, tmp_path, "--antigravity")
    _run_install(monkeypatch, tmp_path, "--antigravity")

    data = _read_settings(tmp_path / ".agents" / "hooks.json")
    assert data == installer._ANTIGRAVITY_HOOKS_TO_INJECT


def test_cursor_all_expected_events_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)

    _run_install(monkeypatch, tmp_path, "--cursor")

    settings = _read_settings(tmp_path / ".cursor" / "hooks.json")
    assert set(settings["hooks"]) == set(installer._CURSOR_HOOKS_TO_INJECT)
    for event, entries in installer._CURSOR_HOOKS_TO_INJECT.items():
        installed = [
            {k: v for k, v in hook.items() if k not in {"failClosed", "timeout"}}
            for hook in settings["hooks"][event]
        ]
        assert installed == entries


def test_cursor_shell_gate_fails_closed_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)

    _run_install(monkeypatch, tmp_path, "--cursor")

    hooks = _read_settings(tmp_path / ".cursor" / "hooks.json")["hooks"]
    assert hooks["beforeShellExecution"][0]["failClosed"] is True
    assert hooks["beforeShellExecution"][0]["timeout"] == 30
    gated = installer.CURSOR_FAIL_CLOSED_EVENTS
    for event, entries in hooks.items():
        if event not in gated:
            assert all("failClosed" not in hook for hook in entries), event


def test_cursor_fail_open_reinstall_removes_fail_closed_and_persists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)

    _run_install(monkeypatch, tmp_path, "--cursor")
    _run_install(monkeypatch, tmp_path, "--cursor", "--fail-open")
    shell = _read_settings(tmp_path / ".cursor" / "hooks.json")["hooks"]["beforeShellExecution"]
    assert shell == [{"command": "rclm-cursor-hooks beforeShellExecution"}]

    # A later plain reinstall (e.g. --repair) keeps the saved fail-open choice.
    _run_install(monkeypatch, tmp_path, "--cursor")
    shell = _read_settings(tmp_path / ".cursor" / "hooks.json")["hooks"]["beforeShellExecution"]
    assert "failClosed" not in shell[0]


def test_cursor_fail_closed_preserves_user_hooks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: name)
    path = tmp_path / ".cursor" / "hooks.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"version": 1, "hooks": {"beforeShellExecution": [{"command": "./mine.sh"}]}})
    )

    _run_install(monkeypatch, tmp_path, "--cursor")

    shell = _read_settings(path)["hooks"]["beforeShellExecution"]
    assert shell[0] == {"command": "./mine.sh"}
    assert shell[1]["failClosed"] is True


def test_local_default_does_not_install_openclaw(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(installer, "_install_openclaw", lambda use_global: pytest.fail())

    _run_install(monkeypatch, tmp_path)

    assert (tmp_path / ".claude" / "settings.json").exists()


def test_global_default_does_not_install_openclaw(tmp_path, monkeypatch):
    """openclaw is opt-in (--openclaw) even for a plain global install."""
    monkeypatch.setattr(installer, "_install_openclaw", lambda use_global: pytest.fail())
    monkeypatch.setattr(
        "sys.argv",
        ["rclm-hooks-install", "--api-key=test-key", "--server-url=http://test.example.com"],
    )
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")

    installer.main()

    assert (tmp_path / ".claude" / "settings.json").exists()


def test_local_default_installs_antigravity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    installed: list[bool] = []
    monkeypatch.setattr(
        installer, "_install_antigravity", lambda use_global: installed.append(use_global)
    )

    _run_install(monkeypatch, tmp_path)

    assert installed == [False]
    assert (tmp_path / ".claude" / "settings.json").exists()


def test_global_default_installs_antigravity(tmp_path, monkeypatch):
    """antigravity is part of the default provider set for a plain global install."""
    installed: list[bool] = []
    monkeypatch.setattr(
        installer, "_install_antigravity", lambda use_global: installed.append(use_global)
    )
    monkeypatch.setattr(
        "sys.argv",
        ["rclm-hooks-install", "--api-key=test-key", "--server-url=http://test.example.com"],
    )
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")

    installer.main()

    assert installed == [True]
    assert (tmp_path / ".claude" / "settings.json").exists()


def test_with_mcp_installs_local_mcp_configs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("rclm.mcp_install._resolve_binary", lambda: "/bin/rclm-mcp")

    _run_install(monkeypatch, tmp_path, "--with-mcp")

    claude = _read_settings(tmp_path / ".claude" / "mcp.json")
    assert claude["mcpServers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }

    cursor = _read_settings(tmp_path / ".cursor" / "mcp.json")
    assert cursor["mcpServers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }

    gemini = _read_settings(tmp_path / ".gemini" / "settings.json")
    assert gemini["mcpServers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }

    codex = (tmp_path / ".codex" / "config.toml").read_text()
    assert "[mcp_servers.reclaimllm]" in codex
    assert 'command = "/bin/rclm-mcp"' in codex
    assert 'args = ["--profile", "runtime"]' in codex
    assert "tool_timeout_sec = 600" in codex

    antigravity = _read_settings(tmp_path / ".agents" / "mcp_config.json")
    assert antigravity["mcpServers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }

    vscode = _read_settings(tmp_path / ".vscode" / "mcp.json")
    assert vscode["servers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }


# ---------------------------------------------------------------------------
# Compression flag
# ---------------------------------------------------------------------------


def test_compress_flag_saves_to_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--compress")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["compression"]["enabled"] is True


def test_compress_on_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path)

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["compression"]["enabled"] is True


def test_no_compress_disables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--no-compress")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["compression"]["enabled"] is False


def test_compress_flag_persists_across_reinstalls(tmp_path, monkeypatch):
    """Once --compress is set, subsequent installs without it preserve the setting."""
    monkeypatch.chdir(tmp_path)

    # First install enables compression.
    _run_install(monkeypatch, tmp_path, "--compress")

    # Second install without --compress should keep it enabled.
    monkeypatch.setattr("sys.argv", ["rclm-hooks-install"])
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    installer.main()

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["compression"]["enabled"] is True


def test_no_compress_persists_across_reinstalls(tmp_path, monkeypatch):
    """Once --no-compress is set, subsequent installs without any flag preserve the opt-out."""
    monkeypatch.chdir(tmp_path)

    # First install disables compression explicitly.
    _run_install(monkeypatch, tmp_path, "--no-compress")

    # Second install with no flags should keep it disabled, not fall back to the new default.
    monkeypatch.setattr("sys.argv", ["rclm-hooks-install"])
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    installer.main()

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["compression"]["enabled"] is False


def _seed_rtk_hook(tmp_path: Path) -> Path:
    settings_path = tmp_path / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [{"type": "command", "command": "rtk bash-tool"}],
                        },
                    ],
                },
            }
        )
    )
    return settings_path


def test_rtk_survives_with_no_compress(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings_path = _seed_rtk_hook(tmp_path)

    _run_install(monkeypatch, tmp_path, "--no-compress")

    settings = _read_settings(settings_path)
    rtk_commands = _hook_commands_for_event(settings, "PreToolUse")
    assert "rtk bash-tool" in rtk_commands


def test_rtk_removed_by_default(tmp_path, monkeypatch):
    """Compress is on by default, so RTK hooks are removed even without --compress."""
    monkeypatch.chdir(tmp_path)
    settings_path = _seed_rtk_hook(tmp_path)

    _run_install(monkeypatch, tmp_path)

    settings = _read_settings(settings_path)
    rtk_commands = _hook_commands_for_event(settings, "PreToolUse")
    assert "rtk bash-tool" not in rtk_commands


# ---------------------------------------------------------------------------
# read-cache / loop-breaker / with-mcp defaults
# ---------------------------------------------------------------------------


def test_read_cache_on_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path)

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["read_cache"] is True


def test_no_read_cache_disables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--no-read-cache")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["read_cache"] is False


def test_loop_breaker_on_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path)

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["loop_breaker"] is True


def test_no_loop_breaker_disables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--no-loop-breaker")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["loop_breaker"] is False


def test_brevity_off_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path)

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["brevity"] is False


def test_brevity_flag_enables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--brevity")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["brevity"] is True


def test_with_mcp_on_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("rclm.mcp_install._resolve_binary", lambda: "/bin/rclm-mcp")

    _run_install(monkeypatch, tmp_path)

    assert (tmp_path / ".claude" / "mcp.json").exists()


def test_handoff_advisor_on_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path)

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["handoff_advisor"] is True
    assert config["handoff_advisor_token_threshold"] == 640_000
    assert config["handoff_advisor_tool_call_threshold"] == 120


def test_no_handoff_advisor_disables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--no-handoff-advisor")

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["handoff_advisor"] is False


def test_no_with_mcp_skips_install(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "rclm.mcp_install.install_mcp",
        lambda **kwargs: pytest.fail("MCP install should be skipped"),
    )

    _run_install(monkeypatch, tmp_path, "--no-with-mcp")

    assert not (tmp_path / ".claude" / "mcp.json").exists()


def test_copilot_hooks_installed_locally(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--copilot")

    rclm_json = tmp_path / ".github" / "hooks" / "rclm.json"
    assert rclm_json.exists()
    data = json.loads(rclm_json.read_text())
    assert "hooks" in data
    for event in ("SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"):
        assert event in data["hooks"]
        assert len(data["hooks"][event]) == 1
        assert "rclm-copilot-hooks" in data["hooks"][event][0]["command"]


def test_copilot_install_offers_historical_sync(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sync_calls = []
    monkeypatch.setattr(
        "rclm.hooks.historical_sync.prompt_and_run_sync",
        lambda providers, **kwargs: sync_calls.append((providers, kwargs)),
    )

    _run_install(monkeypatch, tmp_path, "--copilot")

    assert sync_calls == [(["copilot"], {"resync": True})]


def test_vscode_alias_installs_copilot_hooks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path, "--vscode")

    rclm_json = tmp_path / ".github" / "hooks" / "rclm.json"
    assert rclm_json.exists()
    data = json.loads(rclm_json.read_text())
    assert "PreToolUse" in data["hooks"]


def test_copilot_installed_by_default_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_install(monkeypatch, tmp_path)

    rclm_json = tmp_path / ".github" / "hooks" / "rclm.json"
    assert rclm_json.exists()
