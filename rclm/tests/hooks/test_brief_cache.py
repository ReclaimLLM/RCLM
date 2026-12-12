"""Tests for rclm.hooks.brief_cache."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing

import pytest

from rclm._config import Credentials
from rclm.hooks import brief_cache
from rclm.hooks._project_key import cache_db_path
from rclm.mcp_server import BriefPackAccessDenied

PACK = {
    "etag": "abc123",
    "project_name": "myproj",
    "built_at": "2026-10-30T00:00:00+00:00",
    "sessions": [
        {
            "session_id": "s1",
            "title": "Add weekly digest email",
            "category": "feature",
            "agent_client": "claude",
            "ended_at": "2026-10-20T00:00:00+00:00",
            "summary": "Built the weekly tokens digest.",
            "tags": ["email", "digest"],
            "files": [{"path": "server/alerts/digest_task.py", "sha_after": "deadbeef"}],
        }
    ],
    "files": [
        {
            "path": "server/alerts/digest_task.py",
            "last_session_id": "s1",
            "last_edited_at": "2026-10-20T00:00:00+00:00",
            "sha_after": "deadbeef",
            "busyness": 4,
            "cochange": [{"path": "server/alerts/recipients.py", "sessions_coedited": 3}],
        }
    ],
}


@pytest.fixture(autouse=True)
def isolate_cache_root(tmp_path, monkeypatch):
    monkeypatch.setattr("rclm.hooks._project_key._CACHE_ROOT", tmp_path / "projects")


class TestRebuildCacheAndReadEtag:
    def test_round_trip(self, tmp_path):
        db_path = tmp_path / "brief.sqlite"
        assert brief_cache.read_cached_etag(db_path) is None
        brief_cache.rebuild_cache(db_path, PACK)
        assert brief_cache.read_cached_etag(db_path) == "abc123"

    def test_rebuild_replaces_prior_contents(self, tmp_path):
        db_path = tmp_path / "brief.sqlite"
        brief_cache.rebuild_cache(db_path, PACK)
        second_pack = {**PACK, "etag": "def456", "sessions": [], "files": []}
        brief_cache.rebuild_cache(db_path, second_pack)
        assert brief_cache.read_cached_etag(db_path) == "def456"

    def test_reader_keeps_snapshot_during_atomic_replacement(self, tmp_path):
        db_path = tmp_path / "brief.sqlite"
        brief_cache.rebuild_cache(db_path, PACK)
        with closing(sqlite3.connect(db_path)) as reader:
            reader.execute("BEGIN")
            assert reader.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
            brief_cache.rebuild_cache(db_path, {**PACK, "sessions": [], "files": []})
            assert reader.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
        with closing(sqlite3.connect(db_path)) as reader:
            assert reader.execute("SELECT count(*) FROM sessions").fetchone()[0] == 0

    def test_failed_replacement_keeps_previous_cache(self, tmp_path):
        db_path = tmp_path / "brief.sqlite"
        brief_cache.rebuild_cache(db_path, PACK)
        with pytest.raises(sqlite3.IntegrityError):
            brief_cache.rebuild_cache(db_path, {**PACK, "sessions": PACK["sessions"] * 2})
        assert brief_cache.read_cached_etag(db_path) == "abc123"

    def test_shared_cache_expires_using_last_validation(self, tmp_path, monkeypatch):
        db_path = tmp_path / "brief.sqlite"
        now = brief_cache.time.time()
        brief_cache.rebuild_cache(db_path, {**PACK, "visibility_level": "team"})
        with closing(sqlite3.connect(db_path)) as reader:
            assert brief_cache.cache_is_usable(reader)
            monkeypatch.setattr(
                brief_cache.time,
                "time",
                lambda: now + brief_cache._SHARED_CACHE_MAX_AGE_SECONDS + 1,
            )
            assert not brief_cache.cache_is_usable(reader)
        brief_cache.rebuild_cache(db_path, {**PACK, "visibility_level": "own"})
        with closing(sqlite3.connect(db_path)) as reader:
            reader.execute("DELETE FROM meta WHERE key = 'validated_at'")
            assert brief_cache.cache_is_usable(reader)


class TestScheduleSync:
    def test_no_credentials_does_not_spawn(self, monkeypatch):
        monkeypatch.setattr("rclm.hooks.brief_cache._config.resolve_credentials", lambda: None)
        spawned = []
        monkeypatch.setattr(
            "subprocess.Popen", lambda *a, **kw: spawned.append((a, kw)) or object()
        )
        assert brief_cache.schedule_sync("/tmp/some/repo") is False
        assert not spawned

    def test_spawns_once_then_throttled(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )
        spawned = []
        monkeypatch.setattr(
            "subprocess.Popen", lambda *a, **kw: spawned.append((a, kw)) or object()
        )
        cwd = str(tmp_path)
        assert brief_cache.schedule_sync(cwd) is True
        assert len(spawned) == 1
        # Second call within the TTL window must not spawn again.
        assert brief_cache.schedule_sync(cwd) is False
        assert len(spawned) == 1


class TestRunSync:
    @pytest.mark.asyncio
    async def test_304_does_not_rebuild(self, monkeypatch):
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )

        class _FakeClient:
            async def fetch_brief_pack(self, *a, **kw):
                assert kw["if_none_match"] == "abc123"
                return 304, None, kw.get("if_none_match")

        db_path = cache_db_path("myproj", "k1")
        brief_cache.rebuild_cache(db_path, PACK)
        # The old SQLite layout has an ETag but no successful validation stamp.
        with closing(sqlite3.connect(db_path)) as reader, reader:
            reader.execute("DELETE FROM meta WHERE key = 'validated_at'")
            assert not brief_cache.cache_is_usable(reader)
        monkeypatch.setattr("rclm.mcp_server.ReclaimLLMClient", lambda: _FakeClient())
        rebuilt = []
        monkeypatch.setattr(
            "rclm.hooks.brief_cache.rebuild_cache", lambda *a, **kw: rebuilt.append(True)
        )
        result = await brief_cache.run_sync("myproj")
        assert result is False
        assert not rebuilt
        with closing(sqlite3.connect(db_path)) as reader:
            assert brief_cache.cache_is_usable(reader)

    @pytest.mark.asyncio
    async def test_denial_clears_resolved_cache_and_previous_alias(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )
        initial = cache_db_path("old-alias", "k1")
        resolved = cache_db_path("myproj", "k1")
        for path in (initial, resolved):
            brief_cache.rebuild_cache(path, {**PACK, "visibility_level": "team"})

        class _FakeClient:
            async def resolve_project_name(self, cwd):
                return "myproj"

            async def fetch_brief_pack(self, *args, **kwargs):
                raise BriefPackAccessDenied("revoked")

        monkeypatch.setattr("rclm.mcp_server.ReclaimLLMClient", _FakeClient)
        assert not await brief_cache.run_sync("old-alias", str(tmp_path))
        assert not initial.exists()
        assert not resolved.exists()

    @pytest.mark.asyncio
    async def test_timed_out_sync_does_not_revalidate_stale_cache(self, monkeypatch):
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )
        db_path = cache_db_path("myproj", "k1")
        brief_cache.rebuild_cache(db_path, {**PACK, "visibility_level": "team"})
        with closing(sqlite3.connect(db_path)) as reader, reader:
            reader.execute("UPDATE meta SET value = '0' WHERE key = 'validated_at'")

        class _FakeClient:
            async def fetch_brief_pack(self, *args, **kwargs):
                raise TimeoutError

        monkeypatch.setattr("rclm.mcp_server.ReclaimLLMClient", _FakeClient)
        assert not await brief_cache.run_sync("myproj")
        assert brief_cache.read_cached_etag(db_path) == "abc123"
        with closing(sqlite3.connect(db_path)) as reader:
            assert not brief_cache.cache_is_usable(reader)

    @pytest.mark.asyncio
    async def test_overlapping_sync_skips_an_active_validator(self, monkeypatch):
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )
        started = asyncio.Event()
        finish = asyncio.Event()

        class _FakeClient:
            async def fetch_brief_pack(self, *args, **kwargs):
                started.set()
                await finish.wait()
                return 200, PACK, "abc123"

        monkeypatch.setattr("rclm.mcp_server.ReclaimLLMClient", _FakeClient)
        active = asyncio.create_task(brief_cache.run_sync("myproj"))
        await asyncio.wait_for(started.wait(), timeout=1)
        try:
            assert not await asyncio.wait_for(brief_cache.run_sync("myproj"), timeout=1)
        finally:
            finish.set()
            assert await active

    @pytest.mark.asyncio
    async def test_200_rebuilds_cache(self, monkeypatch):
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )

        class _FakeClient:
            async def fetch_brief_pack(self, *a, **kw):
                return 200, PACK, "abc123"

        monkeypatch.setattr("rclm.mcp_server.ReclaimLLMClient", lambda: _FakeClient())
        result = await brief_cache.run_sync("myproj")
        assert result is True
        db_path = cache_db_path("myproj", "k1")
        assert brief_cache.read_cached_etag(db_path) == "abc123"

    @pytest.mark.asyncio
    async def test_no_cwd_skips_resolution_unchanged(self, monkeypatch):
        """run_sync(project_key) with no cwd (the pre-resolve call signature) must
        behave exactly as before -- no resolve attempt, project_key used as-is."""
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )

        class _FakeClient:
            async def resolve_project_name(self, cwd):
                raise AssertionError("must not be called when cwd is empty")

            async def fetch_brief_pack(self, project_name, **kw):
                assert project_name == "myproj"
                return 200, PACK, "abc123"

        monkeypatch.setattr("rclm.mcp_server.ReclaimLLMClient", lambda: _FakeClient())
        assert await brief_cache.run_sync("myproj") is True

    @pytest.mark.asyncio
    async def test_cwd_resolution_redirects_fetch_and_cache(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )
        fetched_with = []

        class _FakeClient:
            async def resolve_project_name(self, cwd):
                return "Real Server Name"

            async def fetch_brief_pack(self, project_name, **kw):
                fetched_with.append(project_name)
                return 200, {**PACK, "project_name": project_name}, "abc123"

        monkeypatch.setattr("rclm.mcp_server.ReclaimLLMClient", lambda: _FakeClient())
        cwd = str(tmp_path)
        result = await brief_cache.run_sync("myproj-approx", cwd)
        assert result is True
        assert fetched_with == ["Real Server Name"]
        # Cache lands under the resolved name, not the approximation.
        assert brief_cache.read_cached_etag(cache_db_path("Real Server Name", "k1")) == "abc123"
        assert brief_cache.read_cached_etag(cache_db_path("myproj-approx", "k1")) is None

    @pytest.mark.asyncio
    async def test_resolution_failure_falls_back_to_approximation(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "rclm.hooks.brief_cache._config.resolve_credentials",
            lambda: Credentials(server_url="https://example.test", api_key="k1"),
        )

        class _FakeClient:
            async def resolve_project_name(self, cwd):
                raise RuntimeError("server unreachable")

            async def fetch_brief_pack(self, project_name, **kw):
                assert project_name == "myproj-approx"
                return 200, PACK, "abc123"

        monkeypatch.setattr("rclm.mcp_server.ReclaimLLMClient", lambda: _FakeClient())
        result = await brief_cache.run_sync("myproj-approx", str(tmp_path))
        assert result is True
        assert brief_cache.read_cached_etag(cache_db_path("myproj-approx", "k1")) == "abc123"
