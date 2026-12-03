"""Cursor per-turn model capture and subagent child sessions (F1)."""

import json
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest

from rclm.hooks import cursor_handler, session_store
from rclm.hooks.capture_metadata import child_session_id
from rclm.hooks.cursor_transcript import CursorTranscriptData

PARENT = "11111111-1111-4111-8111-111111111111"


def _run(event: str, payload: dict, monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["rclm-cursor-hooks", event])
    monkeypatch.setattr("sys.stdin", StringIO(json.dumps(payload)))
    with pytest.raises(SystemExit):
        cursor_handler.main()


@pytest.fixture(autouse=True)
def _sessions(monkeypatch, tmp_path):
    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions")


def test_before_submit_prompt_records_selected_model(monkeypatch):
    _run(
        "beforeSubmitPrompt",
        {
            "conversation_id": PARENT,
            "prompt": "hi",
            "model": "claude-4.5-sonnet",
            "model_id": "anthropic/claude-sonnet-4-5",
            "generation_id": "g1",
        },
        monkeypatch,
    )

    event = session_store.read_events(PARENT)[0]
    assert event["model"] == "claude-4.5-sonnet"
    assert event["generation_id"] == "g1"


def test_annotate_turn_models_joins_by_prompt_text_in_order():
    events = [
        {"event_type": "UserPromptSubmit", "prompt": "first", "model": "gpt-5"},
        {"event_type": "UserPromptSubmit", "prompt": "second", "model": "claude-4.5-opus"},
    ]
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "<injected context>"},  # unmatched: keeps current turn
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "a3"},
    ]

    used = cursor_handler._annotate_turn_models(messages, events)

    assert [m.get("model") for m in messages if m["role"] == "assistant"] == [
        "gpt-5",
        "gpt-5",
        "claude-4.5-opus",
    ]
    assert messages[1]["model_source"] == "cursor_hook_selected"
    assert "model" not in messages[0]
    assert used == ["gpt-5", "claude-4.5-opus"]


def test_annotate_without_hook_models_leaves_messages_alone():
    messages = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]

    assert cursor_handler._annotate_turn_models(messages, []) == []
    assert "model" not in messages[1]


@patch("rclm.hooks.cursor_handler.upload_single")
@patch("rclm.hooks.cursor_transcript.parse_transcript")
def test_stop_uses_hook_model_when_transcript_has_none(mock_parse, mock_upload, monkeypatch):
    mock_parse.return_value = CursorTranscriptData(
        messages=[
            {"role": "user", "content": "fix it", "timestamp": "t1"},
            {"role": "assistant", "content": "done", "timestamp": "t2"},
        ],
    )
    session_store.append_event(
        PARENT, {"event_type": "UserPromptSubmit", "prompt": "fix it", "model": "gpt-5-codex"}
    )
    mock_upload.return_value = MagicMock()

    with patch("rclm.hooks.cursor_handler._resolve_transcript_path", return_value="/t.jsonl"):
        _run("stop", {"conversation_id": PARENT}, monkeypatch)

    record = mock_upload.call_args[0][0]
    assert record.model == "gpt-5-codex"
    assert record.messages[1]["model"] == "gpt-5-codex"
    assert record.extra_fields["models_used"] == ["gpt-5-codex"]
    assert "prompt_hooks_missing" not in record.capture_warnings


@patch("rclm.hooks.cursor_handler.upload_single")
@patch("rclm.hooks.cursor_transcript.parse_transcript")
def test_stop_flags_missing_prompt_hooks(mock_parse, mock_upload, monkeypatch):
    """Headless CLI: tool hooks fire, prompt hooks don't."""
    mock_parse.return_value = CursorTranscriptData(
        messages=[{"role": "assistant", "content": "ran", "timestamp": "t"}]
    )
    session_store.append_event(PARENT, {"event_type": "PreToolUse", "tool_name": "Shell"})
    mock_upload.return_value = MagicMock()

    with patch("rclm.hooks.cursor_handler._resolve_transcript_path", return_value="/t.jsonl"):
        _run("stop", {"conversation_id": PARENT}, monkeypatch)

    assert "prompt_hooks_missing" in mock_upload.call_args[0][0].capture_warnings


@patch("rclm.hooks.cursor_handler.upload_single")
def test_subagent_stop_uploads_child_with_subagent_model(mock_upload, monkeypatch, tmp_path):
    transcript = tmp_path / "sub-1.jsonl"
    transcript.write_text(
        "\n".join(
            json.dumps(line)
            for line in [
                {"role": "user", "message": {"content": [{"type": "text", "text": "explore"}]}},
                {"role": "assistant", "message": {"content": [{"type": "text", "text": "found"}]}},
            ]
        )
    )
    mock_upload.return_value = MagicMock()
    _run(
        "subagentStart",
        {
            "conversation_id": PARENT,
            "subagent_id": "sa-1",
            "subagent_type": "explore",
            "task": "map repo",
            "subagent_model": "composer-1",
            "model": "claude-4.5-opus",
        },
        monkeypatch,
    )

    _run(
        "subagentStop",
        {
            "conversation_id": PARENT,
            "subagent_type": "explore",
            "task": "map repo",
            "status": "completed",
            "duration_ms": 1500,
            "description": "Map the repo",
            "agent_transcript_path": str(transcript),
            "model": "claude-4.5-opus",
        },
        monkeypatch,
    )

    record = mock_upload.call_args[0][0]
    assert record.session_id == child_session_id(PARENT, "sa-1")
    assert record.model == "composer-1"
    assert record.title == "Map the repo"
    assert record.duration_s == 1.5
    assert record.extra_fields["parent_session_id"] == PARENT
    assert record.extra_fields["agent_type"] == "explore"
    assert record.messages[-1]["model"] == "composer-1"
    assert record.messages[-1]["model_source"] == "cursor_subagent_start"
    uploaded = [
        e for e in session_store.read_events(PARENT) if e["event_type"] == "SubagentUploaded"
    ]
    assert uploaded[0]["subagent_id"] == "sa-1"


@patch("rclm.hooks.cursor_handler.upload_single")
def test_parallel_subagents_pair_first_in_first_out(mock_upload, monkeypatch, tmp_path):
    mock_upload.return_value = MagicMock()
    for sid, model in (("sa-1", "m-one"), ("sa-2", "m-two")):
        _run(
            "subagentStart",
            {
                "conversation_id": PARENT,
                "subagent_id": sid,
                "subagent_type": "shell",
                "task": "same",
                "subagent_model": model,
            },
            monkeypatch,
        )
    transcript = tmp_path / "x.jsonl"
    transcript.write_text(json.dumps({"role": "assistant", "message": {"content": "ok"}}))
    stop = {
        "conversation_id": PARENT,
        "subagent_type": "shell",
        "task": "same",
        "agent_transcript_path": str(transcript),
    }

    _run("subagentStop", stop, monkeypatch)
    _run("subagentStop", stop, monkeypatch)

    models = [call.args[0].model for call in mock_upload.call_args_list]
    assert models == ["m-one", "m-two"]


@patch("rclm.hooks.cursor_handler.upload_single")
def test_subagent_stop_without_transcript_uploads_nothing(mock_upload, monkeypatch, tmp_path):
    _run(
        "subagentStop",
        {"conversation_id": PARENT, "agent_transcript_path": str(tmp_path / "missing.jsonl")},
        monkeypatch,
    )

    assert not mock_upload.called
    assert session_store.read_events(PARENT)[0]["event_type"] == "subagentStop"
