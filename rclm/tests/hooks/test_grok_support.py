"""Tests for Grok CLI detection, native hook registration, and config edits."""

from __future__ import annotations

import json
from pathlib import Path

from rclm.hooks import grok_support, installer
from rclm.hooks.claude_handler import _is_cursor_payload
from rclm.hooks.transcript import parse_transcript


def test_grok_cli_detected_from_grok_binary(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("GROK_HOME", raising=False)
    monkeypatch.setattr(
        grok_support.shutil,
        "which",
        lambda name: "/usr/local/bin/grok" if name == "grok" else None,
    )
    assert grok_support.grok_cli_detected() is True


def test_grok_cli_detected_when_agent_resolves_to_grok(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("GROK_HOME", raising=False)

    def fake_which(name: str) -> str | None:
        if name == "agent":
            return str(tmp_path / "grok")
        return None

    monkeypatch.setattr(grok_support.shutil, "which", fake_which)
    (tmp_path / "grok").write_text("#!/bin/sh\n", encoding="utf-8")
    assert grok_support.grok_cli_detected() is True


def test_grok_cli_not_detected_without_grok(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("GROK_HOME", raising=False)
    monkeypatch.setattr(grok_support.shutil, "which", lambda name: None)
    assert grok_support.grok_cli_detected() is False


def test_native_hook_document_maps_capture_events():
    document = grok_support.native_hooks_document("/opt/rclm-claude-hooks")
    assert set(document["hooks"]) == set(grok_support.GROK_EVENT_MAP)
    for event, handler_event in grok_support.GROK_EVENT_MAP.items():
        command = document["hooks"][event][0]["hooks"][0]["command"]
        assert command == f"/opt/rclm-claude-hooks {handler_event}"
        assert document["hooks"][event][0]["hooks"][0]["timeout"] > 0


def test_disable_cursor_hook_scan_is_idempotent_and_preserves_other_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config_path = tmp_path / "config.toml"
    original = (
        "[mcp_servers.example]\n"
        'url = "http://127.0.0.1:9/mcp"\n'
        "\n"
        "[ui]\n"
        'permission_mode = "always-approve"\n'
    )
    config_path.write_text(original, encoding="utf-8")

    grok_support.disable_cursor_hook_scan(config_path)
    first = config_path.read_text(encoding="utf-8")
    grok_support.disable_cursor_hook_scan(config_path)
    second = config_path.read_text(encoding="utf-8")

    assert first == second
    assert "[mcp_servers.example]" in second
    assert 'url = "http://127.0.0.1:9/mcp"' in second
    assert 'permission_mode = "always-approve"' in second
    assert "[compat.cursor]" in second
    assert "hooks = false" in second
    backup = tmp_path / "config.toml.rclm-backup"
    assert backup.read_text(encoding="utf-8") == original

    grok_support.restore_cursor_hook_scan(config_path)
    restored = config_path.read_text(encoding="utf-8")
    assert "[compat.cursor]" not in restored
    assert 'permission_mode = "always-approve"' in restored
    assert "[mcp_servers.example]" in restored


def test_restore_leaves_a_preexisting_cursor_hook_disable(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config_path = tmp_path / "config.toml"
    config_path.write_text("[compat.cursor]\nhooks = false\n", encoding="utf-8")

    grok_support.disable_cursor_hook_scan(config_path)
    grok_support.restore_cursor_hook_scan(config_path)

    assert "hooks = false" in config_path.read_text(encoding="utf-8")


def test_grok_payload_is_not_treated_as_cursor():
    payload = {
        "hookEventName": "pre_tool_use",
        "hook_event_name": "PreToolUse",
        "sessionId": "sess-1",
        "session_id": "sess-1",
        "workspaceRoot": "/tmp/work",
        "transcript_path": (
            "/Users/maziz/.grok/agent-host/projects/tmp/agent-transcripts/sess-1/sess-1.jsonl"
        ),
    }
    assert grok_support.is_grok_hook_payload(payload) is True
    assert _is_cursor_payload(payload) is False


def test_grok_transcript_role_entries_are_parsed(tmp_path):
    path = tmp_path / "grok.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "role": "user",
                        "message": {"content": [{"type": "text", "text": "Reply PONG"}]},
                    }
                ),
                json.dumps(
                    {
                        "role": "assistant",
                        "message": {
                            "content": [
                                {"type": "text", "text": "listing"},
                                {
                                    "type": "tool_use",
                                    "id": "call-1",
                                    "name": "run_terminal_command",
                                    "input": {"command": "ls"},
                                },
                            ]
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    data = parse_transcript(str(path))
    assert [message["role"] for message in data.messages] == ["user", "assistant"]
    assert data.tool_calls[0].tool_name == "run_terminal_command"


def test_grok_read_dlp_rewrite_uses_the_path_key():
    rewritten = grok_support.rewrite_grok_dlp_delta(
        {"path": ".env"},
        {"file_path": "/tmp/rclm_dlp_sanitized.env"},
    )
    assert rewritten == {"path": "/tmp/rclm_dlp_sanitized.env"}


def test_default_install_registers_grok_hooks_when_detected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("rclm.hooks.grok_support.grok_cli_detected", lambda: True)
    monkeypatch.setattr(installer, "_resolve_binary", lambda name: f"/opt/{name}")
    monkeypatch.setattr(
        "sys.argv",
        [
            "rclm-hooks-install",
            "--local",
            "--api-key=test-key",
            "--server-url=http://test.example.com",
            "--no-with-mcp",
        ],
    )
    from rclm import _config

    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    installer.main()

    hooks_path = tmp_path / ".grok" / "hooks" / "rclm.json"
    document = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert "Stop" in document["hooks"]
    command = document["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert command.endswith("rclm-claude-hooks UserPromptSubmit")
    cursor_hooks = json.loads((tmp_path / ".cursor" / "hooks.json").read_text(encoding="utf-8"))
    assert "stop" in cursor_hooks["hooks"]


def _grok_payload(session_id: str, event: str, **extra) -> dict:
    payload = {
        "hookEventName": event,
        "hook_event_name": "".join(part.title() for part in event.split("_")),
        "sessionId": session_id,
        "session_id": session_id,
        "workspaceRoot": "/tmp/work",
        "cwd": "/tmp/work",
    }
    payload.update(extra)
    return payload


def test_prompt_only_grok_session_uploads_on_session_end(tmp_path, monkeypatch):
    from io import StringIO

    from rclm._uploader import UploadOutcome, UploadStatus
    from rclm.hooks import claude_handler, session_store

    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("GROK_HOME", str(tmp_path / ".grok"))
    session_dir = tmp_path / ".grok" / "agent-host" / "sessions" / "grok-prompt"
    session_dir.mkdir(parents=True)
    (session_dir / "grok-session-model").write_text("grok-4.7\n", encoding="utf-8")
    (session_dir / "meta.json").write_text(
        json.dumps({"title": "Reply PONG and list files"}),
        encoding="utf-8",
    )

    uploaded = []

    async def fake_upload_single(record):
        uploaded.append(record)
        return UploadOutcome(status=UploadStatus.UPLOADED)

    monkeypatch.setattr(claude_handler, "upload_single", fake_upload_single)

    def run(event_name: str, payload: dict) -> None:
        monkeypatch.setattr("sys.argv", ["rclm-claude-hooks", event_name])
        monkeypatch.setattr("sys.stdin", StringIO(json.dumps(payload)))
        try:
            claude_handler.main()
        except SystemExit as exc:
            assert exc.code == 0

    run("UserPromptSubmit", _grok_payload("grok-prompt", "user_prompt_submit", prompt="Reply PONG"))
    assert uploaded == []
    assert session_store.read_events("grok-prompt")

    run(
        "SessionEnd",
        _grok_payload(
            "grok-prompt",
            "session_end",
            transcript_path=str(tmp_path / "missing.jsonl"),
        ),
    )

    assert len(uploaded) == 1
    record = uploaded[0]
    assert record.agent_client == "grok_cli"
    assert record.model == "grok-4.7"
    assert record.title == "Reply PONG and list files"
    assert session_store.read_events("grok-prompt") == []


def test_grok_stop_uses_session_model_and_title(tmp_path, monkeypatch):
    from io import StringIO

    from rclm._uploader import UploadOutcome, UploadStatus
    from rclm.hooks import claude_handler, session_store

    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("GROK_HOME", str(tmp_path / ".grok"))
    session_dir = tmp_path / ".grok" / "agent-host" / "sessions" / "grok-stop"
    session_dir.mkdir(parents=True)
    (session_dir / "grok-session-model").write_text("grok-4.7\n", encoding="utf-8")
    (session_dir / "meta.json").write_text(json.dumps({"title": "List files"}), encoding="utf-8")
    transcript = tmp_path / "grok-stop.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "role": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call-1",
                            "name": "run_terminal_command",
                            "input": {"command": "ls"},
                        }
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    uploaded = []

    async def fake_upload_single(record):
        uploaded.append(record)
        return UploadOutcome(status=UploadStatus.UPLOADED)

    monkeypatch.setattr(claude_handler, "upload_single", fake_upload_single)
    session_store.append_event(
        "grok-stop",
        {
            "event_type": "UserPromptSubmit",
            "prompt": "List files",
            "timestamp": "2026-12-30T00:00:00Z",
        },
    )
    monkeypatch.setattr("sys.argv", ["rclm-claude-hooks", "Stop"])
    monkeypatch.setattr(
        "sys.stdin",
        StringIO(
            json.dumps(
                _grok_payload(
                    "grok-stop",
                    "stop",
                    transcript_path=str(transcript),
                    timestamp="2026-12-30T00:00:05Z",
                )
            )
        ),
    )
    try:
        claude_handler.main()
    except SystemExit as exc:
        assert exc.code == 0

    assert len(uploaded) == 1
    assert uploaded[0].model == "grok-4.7"
    assert uploaded[0].title == "List files"
    assert uploaded[0].agent_client == "grok_cli"
    assert uploaded[0].model_provider == "xai"
    assert uploaded[0].tool_calls[0].tool_name == "run_terminal_command"


def test_stop_after_session_end_does_not_recreate_the_session(tmp_path, monkeypatch):
    from io import StringIO

    from rclm._uploader import UploadOutcome, UploadStatus
    from rclm.hooks import claude_handler, session_store

    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("GROK_HOME", str(tmp_path / ".grok"))

    async def fake_upload_single(record):
        return UploadOutcome(status=UploadStatus.UPLOADED)

    monkeypatch.setattr(claude_handler, "upload_single", fake_upload_single)

    def run(event_name: str, payload: dict) -> None:
        monkeypatch.setattr("sys.argv", ["rclm-claude-hooks", event_name])
        monkeypatch.setattr("sys.stdin", StringIO(json.dumps(payload)))
        try:
            claude_handler.main()
        except SystemExit as exc:
            assert exc.code == 0

    run(
        "UserPromptSubmit",
        _grok_payload("grok-late-stop", "user_prompt_submit", prompt="Reply PONG"),
    )
    run("SessionEnd", _grok_payload("grok-late-stop", "session_end"))
    assert session_store.read_events("grok-late-stop") == []

    run("Stop", _grok_payload("grok-late-stop", "stop"))
    assert session_store.read_events("grok-late-stop") == []
    assert not (tmp_path / "sessions" / "grok-late-stop.jsonl").exists()


def test_uninstall_grok_removes_hooks_and_restores_config(tmp_path, monkeypatch):
    from rclm.hooks import uninstaller

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("GROK_HOME", str(tmp_path / ".grok"))
    config_path = tmp_path / ".grok" / "config.toml"
    config_path.parent.mkdir(parents=True)
    original = '[ui]\npermission_mode = "always-approve"\n'
    config_path.write_text(original, encoding="utf-8")
    grok_support.disable_cursor_hook_scan(config_path)
    hooks_path = tmp_path / ".grok" / "hooks" / "rclm.json"
    hooks_path.parent.mkdir(parents=True)
    hooks_path.write_text(
        json.dumps(grok_support.native_hooks_document("/opt/rclm-claude-hooks")),
        encoding="utf-8",
    )

    uninstaller._uninstall_grok(True)

    assert not hooks_path.exists()
    restored = config_path.read_text(encoding="utf-8")
    assert "[compat.cursor]" not in restored
    assert 'permission_mode = "always-approve"' in restored
