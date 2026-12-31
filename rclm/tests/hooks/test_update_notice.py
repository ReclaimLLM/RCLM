from __future__ import annotations

import contextlib

from rclm import _config, update
from rclm.hooks import bootstrap, updater


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")


def test_updated_notice_is_shown_once(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    updater.record_update_notice("updated", "0.1.42", previous="0.1.41")

    text = bootstrap.update_notice_text()
    assert text == "[rclm] rclm was updated from 0.1.41 to 0.1.42 in the background."
    assert bootstrap.update_notice_text() is None


def test_manual_notice_gives_pip_command(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    updater.record_update_notice("manual", "0.1.42")

    text = bootstrap.update_notice_text()
    assert "0.1.42 is available" in text
    assert "pip install -U rclm" in text


def test_no_notice_when_nothing_recorded(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    assert bootstrap.update_notice_text() is None


def _run_update(monkeypatch, *, success: bool):
    monkeypatch.setattr(
        update, "_parse_flags", lambda: type("A", (), {"check": False, "with_mcp": False})()
    )
    monkeypatch.setattr(update, "installed_version", lambda: "0.1.41")
    monkeypatch.setattr(update, "check_for_update", lambda force=False: "0.1.42")
    monkeypatch.setattr(update, "_sync_redaction_settings", lambda: None)
    monkeypatch.setattr(update, "_sync_org_hook_policy", lambda: None)
    monkeypatch.setattr(update, "_ensure_device_enrollment", lambda **_: None)
    monkeypatch.setattr(update, "apply_update", lambda _v: success)
    with contextlib.suppress(SystemExit):
        update.main()


def test_update_records_updated_notice_on_success(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    _run_update(monkeypatch, success=True)
    notice = _config.load()["update_notice"]
    assert (notice["kind"], notice["version"], notice["previous"]) == (
        "updated",
        "0.1.42",
        "0.1.41",
    )


def test_update_records_manual_notice_on_failure(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    _run_update(monkeypatch, success=False)
    assert _config.load()["update_notice"]["kind"] == "manual"


def test_claude_session_start_shows_notice_to_user_and_model(tmp_path, monkeypatch, capsys):
    import json

    from rclm.hooks import claude_handler, session_store

    _isolate(tmp_path, monkeypatch)
    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions", raising=False)

    async def no_network(*_a, **_k):
        return {}

    monkeypatch.setattr(bootstrap, "fetch", no_network)
    updater.record_update_notice("manual", "0.1.42")

    claude_handler._handle_session_start("sess-1", {"cwd": str(tmp_path)})
    out = json.loads(capsys.readouterr().out)

    assert "pip install -U rclm" in out["systemMessage"]
    assert "pip install -U rclm" in out["hookSpecificOutput"]["additionalContext"]
