import asyncio

from rclm.hooks import bootstrap


class _FailingClient:
    async def hook_bootstrap(self, **_kwargs):
        raise bootstrap.ReclaimLLMError("offline")


def test_fetch_schedules_update_before_network_and_can_opt_out(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(bootstrap, "schedule_session_end_update", lambda: calls.append("x"))
    monkeypatch.setattr(bootstrap, "ReclaimLLMClient", _FailingClient)

    assert asyncio.run(bootstrap.fetch("", include_context=False)) == {}
    assert calls == ["x"]
    asyncio.run(bootstrap.fetch("", include_context=False, schedule_update=False))
    assert calls == ["x"]
