import json
import sys

import pytest

from rclm import _config, cli


@pytest.fixture
def cfg_path(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(_config, "CONFIG_PATH", path)
    return path


def _run(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["rclm", "compression", *argv])
    cli.main()
    return capsys.readouterr().out


def test_set_show_reset_roundtrip(cfg_path, monkeypatch, capsys):
    out = _run(monkeypatch, capsys, "set", "cross_session_outline", "enforce")
    assert "cross_session_outline" in out and "enforce" in out and "member" in out
    assert json.loads(cfg_path.read_text())["compression_overrides"] == {
        "cross_session_outline": "enforce"
    }
    _run(monkeypatch, capsys, "reset", "cross_session_outline")
    assert json.loads(cfg_path.read_text())["compression_overrides"] == {}


def test_warns_when_org_disallows_overrides(cfg_path, monkeypatch, capsys):
    cfg_path.write_text(
        json.dumps({"org_hook_policy": {"allow_member_overrides": False, "compression_modes": {}}})
    )
    out = _run(monkeypatch, capsys, "set", "range_cache", "off")
    assert "does not allow local overrides" in out
