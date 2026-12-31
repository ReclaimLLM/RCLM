"""Focused tests for detached session-end update scheduling."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from rclm import _config
from rclm.hooks import updater


def test_update_check_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setenv("RCLM_AUTO_UPDATE", "false")
    monkeypatch.setattr(
        updater, "_fetch_pypi_latest", lambda: (_ for _ in ()).throw(AssertionError())
    )

    assert updater.check_for_update(force=True) is None
    assert updater.schedule_session_end_update() is False


def test_server_approved_version_bypasses_pypi(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    _config.patch(approved_rclm_version="2.4.0")
    monkeypatch.setattr(updater, "installed_version", lambda: "2.3.0")
    monkeypatch.setattr(
        updater, "_fetch_pypi_latest", lambda: (_ for _ in ()).throw(AssertionError())
    )

    assert updater.check_for_update(force=True) == "2.4.0"


def test_apply_update_pins_selected_version(monkeypatch):
    calls = []
    monkeypatch.setattr(
        updater.subprocess,
        "run",
        lambda command: calls.append(command) or type("Result", (), {"returncode": 0})(),
    )

    assert updater.apply_update("2.4.0") is True
    assert calls == [[updater.sys.executable, "-m", "pip", "install", "--upgrade", "rclm==2.4.0"]]


def test_schedule_starts_detached_child_once(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    calls: list[tuple[list[str], dict]] = []

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))

    monkeypatch.setattr(updater.subprocess, "Popen", fake_popen)

    assert updater.schedule_session_end_update() is True
    assert calls[0][0] == [
        updater.sys.executable,
        "-m",
        "rclm.hooks.updater",
        "--session-end-update",
    ]
    assert calls[0][1]["start_new_session"] is True
    assert _config.load()["last_session_end_update_attempt"]


def test_schedule_respects_daily_cooldown(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    _config.patch(last_session_end_update_attempt=datetime.now(timezone.utc).isoformat())
    monkeypatch.setattr(updater.subprocess, "Popen", lambda *_args, **_kwargs: AssertionError())

    assert updater.schedule_session_end_update() is False


def test_schedule_records_attempt_and_never_raises_when_spawn_fails(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    def fail_popen(*_args, **_kwargs):
        raise OSError("no process")

    monkeypatch.setattr(updater.subprocess, "Popen", fail_popen)

    assert updater.schedule_session_end_update() is False
    assert _config.load()["last_session_end_update_attempt"]


def test_run_session_end_update_skips_existing_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    lock_path, _ = updater._session_end_paths()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text("busy")

    monkeypatch.setattr("rclm.update.main", lambda: AssertionError())

    updater.run_session_end_update()

    assert lock_path.exists()


def _ago(hours: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


def test_failed_attempt_retries_after_an_hour_but_not_sooner(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    now = datetime.now(timezone.utc)
    _config.patch(last_session_end_update_attempt=_ago(0.5))
    assert updater._session_end_attempt_is_recent(_config.load(), now) is True
    _config.patch(last_session_end_update_attempt=_ago(2))
    assert updater._session_end_attempt_is_recent(_config.load(), now) is False


def test_successful_attempt_waits_a_full_day(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    now = datetime.now(timezone.utc)
    _config.patch(last_session_end_update_attempt=_ago(5), last_session_end_update_success=_ago(5))
    assert updater._session_end_attempt_is_recent(_config.load(), now) is True
    _config.patch(
        last_session_end_update_attempt=_ago(25), last_session_end_update_success=_ago(25)
    )
    assert updater._session_end_attempt_is_recent(_config.load(), now) is False


def test_run_records_success_only_on_clean_exit(tmp_path, monkeypatch):
    from rclm import update

    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(
        updater, "_session_end_paths", lambda: (tmp_path / "u.lock", tmp_path / "u.log")
    )
    monkeypatch.setattr(update, "main", lambda: (_ for _ in ()).throw(SystemExit(1)))
    updater.run_session_end_update()
    assert "last_session_end_update_success" not in _config.load()
    monkeypatch.setattr(update, "main", lambda: None)
    updater.run_session_end_update()
    assert _config.load()["last_session_end_update_success"]
