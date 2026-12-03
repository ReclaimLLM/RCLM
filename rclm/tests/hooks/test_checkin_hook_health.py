"""Check-in sends hook_health and only drops the run log once the server accepts it."""

import asyncio
from types import SimpleNamespace

import pytest

from rclm import _config
from rclm.hooks import checkin, hook_health, integrity


class _Resp:
    def __init__(self, status: int):
        self.status = status

    async def text(self) -> str:
        return "{}"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False


class _Session:
    def __init__(self, status: int, sent: list):
        self._status = status
        self._sent = sent

    def post(self, _url, *, json, headers):  # noqa: A002 - mirrors aiohttp
        self._sent.append(json)
        return _Resp(self._status)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False


@pytest.fixture
def _checkin_env(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _config,
        "resolve_credentials",
        lambda: SimpleNamespace(api_key="k", server_url="http://srv"),
    )
    monkeypatch.setattr(_config, "load", lambda: {})
    monkeypatch.setattr(_config, "patch", lambda **_kw: None)
    monkeypatch.setattr(integrity, "collect_client_status", lambda **_kw: {})
    monkeypatch.setattr(checkin, "_STATE_PATH", tmp_path / "checkin_state.json")
    monkeypatch.setattr(checkin.routing, "classify_routing", lambda **_kw: {})


def _send(monkeypatch, status: int) -> list:
    sent: list = []
    monkeypatch.setattr(checkin.aiohttp, "ClientSession", lambda **_kw: _Session(status, sent))
    asyncio.run(checkin.async_checkin(force=True))
    return sent


def test_checkin_sends_hook_health_and_releases_on_success(_checkin_env, monkeypatch):
    with hook_health.track("cursor", "stop"):
        pass

    sent = _send(monkeypatch, 200)

    assert sent[0]["hook_health"]["cursor"]["runs"] == 1
    assert hook_health.claim_summary() == ({}, False)


def test_checkin_keeps_hook_health_when_server_rejects(_checkin_env, monkeypatch):
    with hook_health.track("cursor", "stop"):
        pass

    _send(monkeypatch, 500)
    sent = _send(monkeypatch, 200)

    assert sent[0]["hook_health"]["cursor"]["runs"] == 1


def test_checkin_omits_hook_health_when_no_runs(_checkin_env, monkeypatch):
    sent = _send(monkeypatch, 200)

    assert "hook_health" not in sent[0]
