import hashlib
import json

import pytest

from rclm import _config, mcp_server


def test_load_credentials_prefers_env_over_config(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"server_url": "https://config.test", "api_key": "config-key"})
    )
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    monkeypatch.setenv("RECLAIMLLM_SERVER_URL", "https://env.test")
    monkeypatch.setenv("RECLAIMLLM_API_KEY", "env-key")

    creds = mcp_server._load_credentials()

    assert creds.server_url == "https://env.test"
    assert creds.api_key == "env-key"


def test_load_credentials_reads_config_when_env_unset(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"server_url": "https://config.test", "api_key": "config-key"})
    )
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    monkeypatch.delenv("RECLAIMLLM_SERVER_URL", raising=False)
    monkeypatch.delenv("RECLAIMLLM_API_KEY", raising=False)

    creds = mcp_server._load_credentials()

    assert creds.server_url == "https://config.test"
    assert creds.api_key == "config-key"


def test_load_credentials_uses_env_as_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "missing.json")
    monkeypatch.setenv("RECLAIMLLM_SERVER_URL", "https://env.test")
    monkeypatch.setenv("RECLAIMLLM_API_KEY", "env-key")

    creds = mcp_server._load_credentials()

    assert creds.server_url == "https://env.test"
    assert creds.api_key == "env-key"


def test_highlight_prefers_markdown_highlights():
    session = {
        "session_summary": (
            "## What Happened\nLess specific.\n\n"
            "## Highlights\n- Fixed auth fallback.\n- Added tests.\n\n"
            "## Improvements\n- None."
        )
    }

    assert mcp_server._highlight_for_session(session) == "- Fixed auth fallback.\n- Added tests."


def test_frontend_session_url_uses_frontend_url_env(monkeypatch):
    monkeypatch.setenv("FRONTEND_URL", "https://app.example.test/")

    assert (
        mcp_server._frontend_session_url("session-123")
        == "https://app.example.test/sessions/session-123"
    )


@pytest.mark.asyncio
async def test_get_session_returns_summary_and_link(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    monkeypatch.setenv("FRONTEND_URL", "https://app.test")

    async def fake_request(self, method, path, *, params=None):
        assert method == "GET"
        assert path == "/api/sessions/session-1"
        assert params == {"include_blob": "false"}
        return {
            "session_id": "session-1",
            "record_type": "session",
            "title": "Auth fix",
            "session_summary": "Fixed auth token refresh.",
            "project_name": "ReclaimLLM",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().get_session("session-1")

    assert result["summary"] == "Fixed auth token refresh."
    assert result["link"] == "https://app.test/sessions/session-1"
    assert "blob" not in result


@pytest.mark.asyncio
async def test_get_session_rejects_non_session_record(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    async def fake_request(self, method, path, *, params=None):
        return {"session_id": "proxy-1", "record_type": "proxy"}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    with pytest.raises(mcp_server.ReclaimLLMError, match="record_type=session only"):
        await mcp_server.ReclaimLLMClient().get_session("proxy-1")


@pytest.mark.asyncio
async def test_filter_sessions_uses_postgres_without_text_or_record_type_params(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    seen_params = {}

    async def fake_request(self, method, path, *, params=None):
        assert method == "GET"
        assert path == "/api/sessions/filter"
        seen_params.update(params or {})
        return {
            "sessions": [
                {
                    "session_id": "session-1",
                    "title": "Touched auth.tsx",
                    "session_summary": "Changed auth UI.",
                }
            ]
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().filter_sessions(
        project_name=None,
        file_path="auth.tsx",
        limit=8,
        min_turns=5,
        min_tool_calls=5,
        include_changed_files=True,
    )

    assert "text_query" not in seen_params
    assert seen_params["file_path"] == "auth.tsx"
    assert seen_params["include_changed_files"] == "true"
    assert seen_params["min_turns"] == 5
    assert seen_params["min_tool_calls"] == 5
    assert "record_type" not in seen_params
    assert result["sessions"][0]["title"] == "Touched auth.tsx"


@pytest.mark.asyncio
async def test_search_sessions_passes_scope_param(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    seen_params = {}

    async def fake_request(self, method, path, *, params=None):
        assert path == "/api/sessions/search"
        seen_params.update(params or {})
        return {"sessions": [], "scope": "team"}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().search_sessions(
        "auth bug",
        project_name=None,
        file_path=None,
        limit=5,
        scope="team",
    )

    assert seen_params["scope"] == "team"
    assert result["scope"] == "team"


@pytest.mark.asyncio
async def test_search_sessions_omits_scope_param_by_default(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    seen_params = {}

    async def fake_request(self, method, path, *, params=None):
        seen_params.update(params or {})
        return {"sessions": []}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    await mcp_server.ReclaimLLMClient().search_sessions(
        "auth bug",
        project_name=None,
        file_path=None,
        limit=5,
    )

    assert "scope" not in seen_params


@pytest.mark.asyncio
async def test_search_sessions_passes_ingestion_date_range(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    seen_params = {}

    async def fake_request(self, method, path, *, params=None):
        seen_params.update(params or {})
        return {"sessions": []}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    await mcp_server.ReclaimLLMClient().filter_sessions(
        project_name=None,
        file_path="src/auth.tsx",
        limit=5,
        date_from="2026-07-08",
        date_to="2026-07-30",
    )

    assert seen_params["date_from"] == "2026-07-08"
    assert seen_params["date_to"] == "2026-07-30"


@pytest.mark.asyncio
async def test_search_sessions_rejects_empty_text_query(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    with pytest.raises(mcp_server.ReclaimLLMError, match="query is required"):
        await mcp_server.ReclaimLLMClient().search_sessions(
            "   ",
            project_name=None,
            file_path=None,
            limit=5,
        )


@pytest.mark.parametrize(
    ("date_from", "date_to", "message"),
    [
        ("07/08/2026", None, "date_from must be an ISO date"),
        ("2026-07-30", "2026-07-30", "date_from must be earlier"),
        ("2026-07-31", "2026-07-30", "date_from must be earlier"),
    ],
)
def test_validate_date_range_rejects_invalid_or_empty_windows(date_from, date_to, message):
    with pytest.raises(mcp_server.ReclaimLLMError, match=message):
        mcp_server._validated_date_range(date_from, date_to)


@pytest.mark.asyncio
async def test_search_sessions_rejects_invalid_scope(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    with pytest.raises(mcp_server.ReclaimLLMError):
        await mcp_server.ReclaimLLMClient().search_sessions(
            "auth bug",
            project_name=None,
            file_path=None,
            limit=5,
            scope="everyone",
        )


def test_session_search_result_includes_owner_fields_when_shared():
    session = {
        "session_id": "session-1",
        "title": "Auth fix",
        "user_email": "teammate@example.com",
        "user_display_name": "Teammate",
    }

    result = mcp_server._session_search_result(session)

    assert result["owner_email"] == "teammate@example.com"
    assert result["owner_name"] == "Teammate"


def test_session_search_result_omits_owner_fields_when_own_session():
    session = {"session_id": "session-1", "title": "Auth fix"}

    result = mcp_server._session_search_result(session)

    assert "owner_email" not in result
    assert "owner_name" not in result


def test_session_search_result_includes_changed_files_for_history_followup():
    session = {
        "session_id": "session-1",
        "title": "Auth fix",
        "changed_files": [
            {
                "file_path": "src/auth.tsx",
                "operation": "edit",
                "is_new_file": False,
                "lines_added": 8,
                "lines_removed": 2,
            }
        ],
        "changed_files_total": 4,
        "changed_files_truncated": True,
    }

    result = mcp_server._session_search_result(session)

    assert result["changed_files"][0]["file_path"] == "src/auth.tsx"
    assert result["changed_files_total"] == 4
    assert result["changed_files_truncated"] is True


@pytest.mark.asyncio
async def test_file_brief_reshapes_search_result(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    seen_params = {}

    async def fake_request(self, method, path, *, params=None):
        if path == "/api/signals/file-brief":
            return {"signal": None}
        assert path == "/api/sessions/filter"
        seen_params.update(params or {})
        return {
            "sessions": [
                {"session_id": "s1", "title": "Fixed auth", "session_summary": "..."},
                {"session_id": "s2", "title": "Refactored auth", "session_summary": "..."},
            ],
            "scope": "team",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().file_brief("src/auth.tsx", limit=5, scope="team")

    assert seen_params["file_path"] == "src/auth.tsx"
    assert seen_params["scope"] == "team"
    assert "text_query" not in seen_params
    assert result["path"] == "src/auth.tsx"
    assert result["touch_count"] == 2
    assert result["scope"] == "team"
    assert len(result["sessions"]) == 2


@pytest.mark.asyncio
async def test_most_recent_complete_session_uses_filter_endpoint(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    seen_paths = []

    async def fake_request(self, method, path, *, params=None):
        seen_paths.append(path)
        if path == "/api/sessions/filter":
            return {
                "sessions": [
                    {
                        "session_id": "session-1",
                        "record_type": "session",
                    }
                ]
            }
        return {
            "session_id": "session-1",
            "record_type": "session",
            "ended_at": "2026-08-01T12:00:00Z",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    session_id = await mcp_server.ReclaimLLMClient().most_recent_complete_session_id()

    assert session_id == "session-1"
    assert seen_paths[0] == "/api/sessions/filter"


@pytest.mark.asyncio
async def test_file_brief_no_touches(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    async def fake_request(self, method, path, *, params=None):
        return {"sessions": []}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().file_brief("new_file.py", limit=5, scope=None)

    assert result["touch_count"] == 0
    assert result["sessions"] == []


@pytest.mark.asyncio
async def test_file_brief_carries_open_p2_signal(tmp_path, monkeypatch):
    """PRD §6.5.1: file_brief enrichment -- the agent sees "read in 31
    sessions across 4 contributors" exactly when it's about to re-read the
    file itself."""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    async def fake_request(self, method, path, *, params=None):
        if path == "/api/signals/file-brief":
            return {
                "signal": {
                    "path": "server/routes/sessions.py",
                    "session_count": 31,
                    "contributor_count": 4,
                    "summary": "read in 31 sessions across 4 contributor(s) -- a structural summary in CLAUDE.md is recommended.",
                }
            }
        return {"sessions": [], "scope": None}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().file_brief(
        "server/routes/sessions.py", limit=5, scope=None
    )

    assert result["signal"]["session_count"] == 31
    assert result["signal"]["contributor_count"] == 4


@pytest.mark.asyncio
async def test_file_brief_survives_signal_lookup_failure(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    async def fake_request(self, method, path, *, params=None):
        if path == "/api/signals/file-brief":
            raise mcp_server.ReclaimLLMError("boom")
        return {"sessions": [], "scope": None}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().file_brief("file.py", limit=5, scope=None)

    assert result["signal"] is None
    assert result["touch_count"] == 0


@pytest.mark.asyncio
async def test_signals_tool_returns_shaped_list(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    seen = {}

    async def fake_request(self, method, path, *, params=None):
        seen["path"] = path
        seen["params"] = params
        return {
            "items": [
                {
                    "pattern": "P2",
                    "scope_type": "project",
                    "evidence": {"top_files": []},
                    "projected_savings": None,
                }
            ]
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().signals(cwd="/some/project")

    assert seen["path"] == "/api/signals/for-session"
    assert seen["params"] == {"cwd": "/some/project"}
    assert result["signals"][0]["pattern"] == "P2"
    assert result["signals"][0]["scope"] == "project"


@pytest.mark.asyncio
async def test_handoff_wraps_export_context(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    calls = []

    async def fake_request(self, method, path, *, params=None):
        calls.append({"method": method, "path": path, "params": params})
        if method == "GET" and path == "/api/sessions/session-1":
            return {"session_id": "session-1", "record_type": "session"}
        if path == "/api/signals/mark-acted":
            return {}
        return {"context_document": "## Task Overview\n...", "token_estimate": 1200}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().handoff(
        "session-1", include_diffs=True, max_diff_lines=50
    )

    assert calls[1]["path"] == "/api/sessions/session-1/export-context"
    assert result["session_id"] == "session-1"
    assert result["handoff_document"] == "## Task Overview\n..."
    assert result["token_estimate"] == 1200
    assert "instructions" in result


@pytest.mark.asyncio
async def test_handoff_marks_signals_acted(tmp_path, monkeypatch):
    """handoff() closes the loop on whether its prescribed fix got used
    (PRD §6.5.2): after export-context succeeds, it fires a mark-acted call
    for the same session_id."""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    calls = []

    async def fake_request(self, method, path, *, params=None):
        calls.append({"method": method, "path": path, "params": params})
        if method == "GET" and path == "/api/sessions/session-2":
            return {"session_id": "session-2", "record_type": "session"}
        if path == "/api/signals/mark-acted":
            return {}
        return {"context_document": "doc", "token_estimate": 10}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    await mcp_server.ReclaimLLMClient().handoff("session-2", include_diffs=False, max_diff_lines=10)

    mark_acted_calls = [c for c in calls if c["path"] == "/api/signals/mark-acted"]
    assert len(mark_acted_calls) == 1
    assert mark_acted_calls[0]["method"] == "POST"
    assert mark_acted_calls[0]["params"] == {"session_id": "session-2"}


@pytest.mark.asyncio
async def test_handoff_survives_mark_acted_failure(tmp_path, monkeypatch):
    """A failing mark-acted call must never break the handoff response the
    user is waiting on."""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    async def fake_request(self, method, path, *, params=None):
        if method == "GET" and path == "/api/sessions/session-3":
            return {"session_id": "session-3", "record_type": "session"}
        if path == "/api/signals/mark-acted":
            raise mcp_server.ReclaimLLMError("boom")
        return {"context_document": "doc", "token_estimate": 10}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().handoff(
        "session-3", include_diffs=False, max_diff_lines=10
    )

    assert result["session_id"] == "session-3"
    assert result["handoff_document"] == "doc"


class _FakeTransferContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def iter_chunked(self, _size: int):
        async def iterator():
            for chunk in self._chunks:
                yield chunk

        return iterator()


class _FakeTransferResponse:
    def __init__(self, content: bytes) -> None:
        digest = hashlib.sha256(content).hexdigest()
        self.status = 200
        self.content_length = len(content)
        self.content = _FakeTransferContent([content[:7], content[7:]])
        self.headers = {
            "X-ReclaimLLM-Transfer-Schema": "reclaimllm.session-transfer.v1",
            "X-ReclaimLLM-Transfer-SHA256": digest,
            "X-ReclaimLLM-Transfer-Bytes": str(len(content)),
            "X-ReclaimLLM-Transfer-Token-Estimate": "42",
        }

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeTransferSession:
    def __init__(self, content: bytes) -> None:
        self._content = content

    def get(self, _url: str):
        return _FakeTransferResponse(self._content)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
async def test_transfer_session_streams_verified_artifact(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    content = b'{"schema_version":"reclaimllm.session-transfer.v1","payload":{}}'
    session_kwargs = {}

    def fake_client_session(**kwargs):
        session_kwargs.update(kwargs)
        return _FakeTransferSession(content)

    monkeypatch.setattr(mcp_server.aiohttp, "ClientSession", fake_client_session)
    real_write_transfer_stream = mcp_server.write_transfer_stream

    async def write_to_test_root(chunks, *, max_bytes):
        return await real_write_transfer_stream(
            chunks,
            root=tmp_path / "transfers",
            max_bytes=max_bytes,
        )

    monkeypatch.setattr(mcp_server, "write_transfer_stream", write_to_test_root)

    async def session_metadata(self, session_id: str):
        return {"session_id": session_id, "record_type": "session"}

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "fetch_session_metadata", session_metadata)

    result = await mcp_server.ReclaimLLMClient().transfer_session("session-1")

    assert result["complete"] is True
    assert result["schema_version"] == "reclaimllm.session-transfer.v1"
    assert result["token_estimate"] == 42
    assert result["sha256"] == hashlib.sha256(content).hexdigest()
    assert session_kwargs["timeout"].total == 600
    with open(result["artifact_path"], "rb") as artifact_file:
        assert artifact_file.read() == content


@pytest.mark.asyncio
async def test_transfer_session_is_registered_as_mcp_tool():
    tools = await mcp_server.build_mcp_server(profile="analytics").list_tools()

    assert "transfer_session" in {tool.name for tool in tools}


@pytest.mark.asyncio
async def test_search_tools_do_not_expose_record_type_override():
    tools = {
        tool.name: tool for tool in await mcp_server.build_mcp_server(profile="full").list_tools()
    }

    for name in ("search_sessions", "filter_sessions", "search_by_filename"):
        assert "record_type" not in tools[name].inputSchema.get("properties", {})


@pytest.mark.asyncio
async def test_filter_sessions_is_registered_as_no_query_postgres_tool():
    tools = {
        tool.name: tool for tool in await mcp_server.build_mcp_server(profile="full").list_tools()
    }

    schema = tools["filter_sessions"].inputSchema
    properties = schema["properties"]
    assert "query" not in properties
    assert "text_query" not in properties
    assert properties["limit"]["default"] == 50
    assert {
        "provider",
        "model",
        "model_family",
        "date_from",
        "date_to",
        "min_turns",
        "min_tool_calls",
    } <= properties.keys()


@pytest.mark.asyncio
async def test_filter_sessions_tool_calls_postgres_client_with_metadata_filters(monkeypatch):
    captured = {}
    monkeypatch.setenv("RECLAIMLLM_SERVER_URL", "https://api.test")
    monkeypatch.setenv("RECLAIMLLM_API_KEY", "test-key")

    async def fake_filter_sessions(self, **kwargs):
        captured.update(kwargs)
        return {"sessions": [], "scope": "mine"}

    monkeypatch.setattr(
        mcp_server.ReclaimLLMClient,
        "filter_sessions",
        fake_filter_sessions,
    )

    await mcp_server.build_mcp_server(profile="full").call_tool(
        "filter_sessions",
        {
            "provider": "codex",
            "date_from": "2026-07-24",
            "date_to": "2026-08-09",
            "scope": "mine",
            "limit": 100,
            "min_turns": 5,
            "min_tool_calls": 5,
        },
    )

    assert captured["provider"] == "codex"
    assert captured["date_from"] == "2026-07-24"
    assert captured["date_to"] == "2026-08-09"
    assert captured["scope"] == "mine"
    assert captured["limit"] == 100
    assert captured["min_turns"] == 5
    assert captured["min_tool_calls"] == 5
    assert captured["include_changed_files"] is False


@pytest.mark.asyncio
async def test_replay_tools_default_minimums_to_five():
    tools = {
        tool.name: tool
        for tool in await mcp_server.build_mcp_server(profile="analytics").list_tools()
    }

    for name in ("replay_eligibility", "replay_session", "replay_corpus", "replay_compare"):
        properties = tools[name].inputSchema["properties"]
        assert properties["min_turns"]["default"] == 5
        assert properties["min_tool_calls"]["default"] == 5


def test_missing_credentials_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "CONFIG_PATH", tmp_path / "missing.json")
    monkeypatch.delenv("RECLAIMLLM_SERVER_URL", raising=False)
    monkeypatch.delenv("RECLAIMLLM_API_KEY", raising=False)

    with pytest.raises(mcp_server.ReclaimLLMError) as exc_info:
        mcp_server._load_credentials()

    assert "rclm-login" in str(exc_info.value)


class _FakeAuthFailureResponse:
    def __init__(self, status: int) -> None:
        self.status = status

    async def text(self) -> str:
        return "unauthorized"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeAuthFailureSession:
    def __init__(self, status: int) -> None:
        self._status = status

    def request(self, method, url, params=None):
        return _FakeAuthFailureResponse(self._status)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
async def test_request_raises_clear_message_on_401(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "revoked-key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    session_kwargs = {}

    def fake_client_session(**kwargs):
        session_kwargs.update(kwargs)
        return _FakeAuthFailureSession(401)

    monkeypatch.setattr(mcp_server.aiohttp, "ClientSession", fake_client_session)

    client = mcp_server.ReclaimLLMClient()
    with pytest.raises(mcp_server.ReclaimLLMError) as exc_info:
        await client._request("GET", "/api/sessions")

    assert "rclm-login" in str(exc_info.value)
    assert session_kwargs["timeout"].total == 600
    assert session_kwargs["headers"]["X-ReclaimLLM-Client"] == "mcp"


def test_reclaimllm_client_headers_contain_mcp_identifier(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "test-key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    client = mcp_server.ReclaimLLMClient()
    assert client.headers["X-ReclaimLLM-Client"] == "mcp"
    assert client.headers["X-API-Key"] == "test-key"


@pytest.mark.asyncio
async def test_runtime_profile_toolset_and_schema_smaller_than_full(monkeypatch):
    monkeypatch.delenv("RCLM_MCP_PROFILE", raising=False)
    runtime_tools = await mcp_server.build_mcp_server().list_tools()
    full_tools = await mcp_server.build_mcp_server(profile="full").list_tools()

    runtime_names = {tool.name for tool in runtime_tools}
    full_names = {tool.name for tool in full_tools}

    assert len(runtime_tools) <= 6
    assert runtime_names == {
        "search_sessions",
        "team_file_brief",
        "who_touched_this",
        "lookup_error_signature",
        "handoff",
    }
    assert runtime_names < full_names
    assert {
        "filter_sessions",
        "search_by_filename",
        "get_session",
        "summarize_session",
        "file_brief",
        "list_projects",
        "transfer_session",
        "signals",
        "replay_eligibility",
        "replay_session",
        "replay_corpus",
        "replay_compare",
    } <= full_names

    runtime_serialized = json.dumps([tool.model_dump(mode="json") for tool in runtime_tools])
    full_serialized = json.dumps([tool.model_dump(mode="json") for tool in full_tools])
    assert len(runtime_serialized) < len(full_serialized)
    assert mcp_server._count_output_tokens(runtime_serialized) < mcp_server._count_output_tokens(
        full_serialized
    )

    for tool in full_tools:
        assert tool.description
        assert len(tool.description) <= 120, f"{tool.name} description exceeds 120 chars"


@pytest.mark.asyncio
async def test_analytics_profile_and_env_resolution(monkeypatch):
    monkeypatch.setenv("RCLM_MCP_PROFILE", "analytics")
    analytics_tools = await mcp_server.build_mcp_server().list_tools()

    assert {tool.name for tool in analytics_tools} == {
        "replay_eligibility",
        "replay_session",
        "replay_corpus",
        "replay_compare",
        "signals",
        "list_projects",
        "transfer_session",
    }


def test_mcp_entrypoint_cli_profile_flag_and_env_precedence(monkeypatch):
    from rclm import cli

    captured = []
    monkeypatch.setattr(
        mcp_server, "run_mcp_server", lambda *, profile=None: captured.append(profile)
    )
    monkeypatch.setenv("RCLM_MCP_PROFILE", "full")

    mcp_server.main([])
    mcp_server.main(["--profile", "analytics"])
    monkeypatch.setattr("sys.argv", ["rclm", "mcp", "--profile", "runtime"])
    cli.main()

    assert captured == ["full", "analytics", "runtime"]

    monkeypatch.setenv("RCLM_MCP_PROFILE", "invalid-profile")
    with pytest.raises(SystemExit):
        mcp_server.main([])


@pytest.mark.asyncio
async def test_team_file_brief_batches_files_and_contributors(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    async def fake_request(self, method, path, *, params=None):
        if path == "/api/signals/file-brief":
            if params and params.get("path") == "src/auth.py":
                return {
                    "signal": {
                        "session_count": 19,
                        "contributor_count": 3,
                        "summary": "read in 19 sessions across 3 contributor(s).",
                    }
                }
            return {"signal": None}
        assert path == "/api/sessions/filter"
        fp = (params or {}).get("file_path")
        return {
            "sessions": [
                {
                    "session_id": f"s-{fp}",
                    "title": f"Updated {fp}",
                    "session_summary": "## Highlights\n- Tightened token validation.",
                    "ingested_at": "2026-12-20T10:00:00Z",
                    "user_display_name": "Alice" if fp == "src/auth.py" else None,
                    "changed_files": [
                        {
                            "file_path": fp,
                            "operation": "edit",
                            "lines_added": 14,
                            "lines_removed": 3,
                        }
                    ],
                }
            ],
            "scope": "team",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().team_file_brief(
        ["src/auth.py", "src/auth.py", "src/db.py"],
        limit=3,
        project_name="ReclaimLLM",
    )

    assert len(result["files"]) == 2
    assert result["scope"] == "team"
    assert result["truncated"] is False
    assert result["files"][0]["path"] == "src/auth.py"
    assert result["files"][0]["contributors"] == ["Alice"]
    assert result["files"][0]["sessions"][0]["change"]["lines_added"] == 14
    assert result["files"][0]["signal"]["session_count"] == 19
    assert result["files"][1]["contributors"] == ["self"]
    assert result["token_estimate"] <= mcp_server._TEAM_FILE_BRIEF_MAX_OUTPUT_TOKENS


@pytest.mark.asyncio
async def test_team_file_brief_enforces_hard_output_token_cap(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    verbose_summary = "## Highlights\n" + "\n".join(
        f"- Detailed architectural note number {idx} covering retry state and auth edge cases."
        for idx in range(40)
    )

    async def fake_request(self, method, path, *, params=None):
        if path == "/api/signals/file-brief":
            return {
                "signal": {
                    "session_count": 42,
                    "contributor_count": 5,
                    "summary": "Groundhog signal " * 30,
                }
            }
        fp = (params or {}).get("file_path")
        return {
            "sessions": [
                {
                    "session_id": f"session-{fp}-{i}",
                    "title": f"Large refactor across subsystem {fp} iteration {i} " * 4,
                    "session_summary": verbose_summary,
                    "ingested_at": "2026-12-20T10:00:00Z",
                    "user_display_name": f"Contributor {i}",
                    "changed_files": [
                        {
                            "file_path": fp,
                            "operation": "edit",
                            "lines_added": 120,
                            "lines_removed": 45,
                        }
                    ],
                }
                for i in range(5)
            ],
            "scope": "org",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    paths = [f"server/modules/feature_{i}/handler_service.py" for i in range(12)]
    result = await mcp_server.ReclaimLLMClient().team_file_brief(paths, limit=5)

    serialized = json.dumps(result, ensure_ascii=False)
    actual_tokens = mcp_server._count_output_tokens(serialized)
    assert actual_tokens <= mcp_server._TEAM_FILE_BRIEF_MAX_OUTPUT_TOKENS
    assert result["token_estimate"] <= mcp_server._TEAM_FILE_BRIEF_MAX_OUTPUT_TOKENS
    assert result["truncated"] is True


@pytest.mark.asyncio
async def test_who_touched_this_aggregates_contributors_and_caps_tokens(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)

    async def fake_request(self, method, path, *, params=None):
        assert path == "/api/sessions/filter"
        return {
            "sessions": [
                {
                    "session_id": "s-1",
                    "title": "Fix race condition in billing webhook",
                    "session_summary": "## Highlights\n- Added idempotency lock.",
                    "ingested_at": "2026-12-22T12:00:00Z",
                    "user_email": "alice@example.com",
                    "user_display_name": "Alice",
                    "changed_files": [
                        {
                            "file_path": "server/billing.py",
                            "operation": "edit",
                            "lines_added": 25,
                            "lines_removed": 4,
                            "last_touch_at": "2026-12-22T11:58:00Z",
                        }
                    ],
                },
                {
                    "session_id": "s-2",
                    "title": "Follow-up billing cleanup",
                    "session_summary": "## Highlights\n- Trimmed unused helper.",
                    "ingested_at": "2026-12-21T09:00:00Z",
                    "user_email": "alice@example.com",
                    "user_display_name": "Alice",
                    "changed_files": [
                        {
                            "file_path": "server/billing.py",
                            "operation": "edit",
                            "lines_added": 5,
                            "lines_removed": 11,
                            "last_touch_at": "2026-12-21T08:55:00Z",
                        }
                    ],
                },
                {
                    "session_id": "s-3",
                    "title": "Initial billing scaffolding",
                    "session_summary": "## Highlights\n- Created module.",
                    "ingested_at": "2026-12-18T09:00:00Z",
                    "changed_files": [
                        {
                            "file_path": "server/billing.py",
                            "operation": "write",
                            "lines_added": 80,
                            "lines_removed": 0,
                        }
                    ],
                },
            ],
            "scope": "org",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().who_touched_this(
        "server/billing.py", days=14, limit=5
    )

    assert result["total_sessions"] == 3
    assert len(result["contributors"]) == 2
    alice = result["contributors"][0]
    assert alice["contributor"] == "Alice"
    assert alice["is_self"] is False
    assert alice["session_count"] == 2
    assert alice["lines_added"] == 30
    assert alice["lines_removed"] == 15
    assert alice["latest_session_id"] == "s-1"
    own = result["contributors"][1]
    assert own["contributor"] == "self"
    assert own["is_self"] is True
    assert result["token_estimate"] <= mcp_server._WHO_TOUCHED_MAX_OUTPUT_TOKENS

    # Stress-test hard token cap with 15 verbose contributors
    async def flood_request(self, method, path, *, params=None):
        return {
            "sessions": [
                {
                    "session_id": f"session-{i}",
                    "title": f"Extensive subsystem migration step {i} " * 5,
                    "session_summary": ("Detailed changelog entry for contributor. " * 25),
                    "ingested_at": f"2026-12-{10 + (i % 15):02d}T10:00:00Z",
                    "user_email": f"dev{i}@example.com",
                    "user_display_name": f"Developer Number {i}",
                }
                for i in range(25)
            ],
            "scope": "org",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", flood_request)
    capped = await mcp_server.ReclaimLLMClient().who_touched_this("server/billing.py", limit=15)
    serialized = json.dumps(capped, ensure_ascii=False)
    assert mcp_server._count_output_tokens(serialized) <= mcp_server._WHO_TOUCHED_MAX_OUTPUT_TOKENS
    assert capped["truncated"] is True


@pytest.mark.asyncio
async def test_lookup_error_signature_normalizes_trace_boosts_fixes_and_caps_tokens(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"server_url": "https://api.test", "api_key": "key"}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    seen_queries = []

    traceback_text = (
        "\x1b[31mTraceback (most recent call last):\x1b[0m\n"
        '  File "/Users/alice/work/.venv/lib/python3.12/site-packages/fastapi/routing.py", line 201, in app\n'
        '  File "/Users/alice/Desktop/ReclaimLLM/server/auth.py", line 142, in verify_token\n'
        "    raise AuthError('expired')\n"
        "AuthTokenError: token 123e4567-e89b-12d3-a456-426614174000 failed at 0x7f8b1c2d3e40 "
        "on 2026-12-24T11:15:00Z in /Users/alice/.reclaimllm/config.json"
    )

    async def fake_request(self, method, path, *, params=None):
        assert path == "/api/sessions/search"
        seen_queries.append(dict(params or {}))
        return {
            "sessions": [
                {
                    "session_id": "s-unrelated",
                    "title": "Docs update for auth",
                    "session_category": "feat",
                    "session_summary": "## Highlights\n- Mentioned AuthTokenError in docs.",
                    "changed_files": [{"file_path": "docs/auth.md", "operation": "edit"}],
                },
                {
                    "session_id": "s-fix",
                    "title": "Fix AuthTokenError refresh race",
                    "session_category": "fix",
                    "session_summary": "## Highlights\n- Handled expired token refresh in verify_token.",
                    "user_display_name": "Bob",
                    "changed_files": [{"file_path": "server/auth.py", "operation": "edit"}],
                },
            ],
            "scope": "team",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", fake_request)

    result = await mcp_server.ReclaimLLMClient().lookup_error_signature(traceback_text, limit=5)

    assert "<uuid>" in result["normalized_signature"]
    assert "<hex>" in result["normalized_signature"]
    assert "<ts>" in result["normalized_signature"]
    assert "<home>" in result["normalized_signature"]
    assert "123e4567" not in result["normalized_signature"]
    assert any(p.endswith("server/auth.py") for p in result["extracted_files"])
    assert not any("site-packages" in p for p in result["extracted_files"])
    assert result["matches"][0]["session_id"] == "s-fix"
    assert result["matches"][0]["category"] == "fix"
    assert result["matches"][0]["owner"] == "Bob"
    assert seen_queries[0]["text_query"] == result["normalized_signature"]

    # Stress-test hard output token cap
    async def flood_search(self, method, path, *, params=None):
        return {
            "sessions": [
                {
                    "session_id": f"s-{i}",
                    "title": f"Fix recurring database pool timeout issue {i} " * 4,
                    "session_category": "fix",
                    "project_name": "ReclaimLLM-server",
                    "session_summary": (
                        "Root cause and mitigation details for pool exhaustion. " * 30
                    ),
                    "changed_files": [
                        {"file_path": f"server/db/pool_manager_{j}.py", "operation": "edit"}
                        for j in range(3)
                    ],
                }
                for i in range(15)
            ],
            "scope": "org",
        }

    monkeypatch.setattr(mcp_server.ReclaimLLMClient, "_request", flood_search)
    capped = await mcp_server.ReclaimLLMClient().lookup_error_signature(traceback_text, limit=10)
    serialized = json.dumps(capped, ensure_ascii=False)
    assert mcp_server._count_output_tokens(serialized) <= mcp_server._LOOKUP_ERROR_MAX_OUTPUT_TOKENS
    assert capped["truncated"] is True
