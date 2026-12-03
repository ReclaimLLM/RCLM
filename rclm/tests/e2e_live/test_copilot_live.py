"""Exercise installed ReclaimLLM hooks through the GitHub Copilot CLI."""

from . import prompts
from .live import NOTES_MARKER, live_session

_READ_NOTES = "Run exactly `cat notes.txt` as one shell command, then reply with its output."
_RESUME = "Repeat the first line of your previous reply verbatim. Do not use any tools."


def test_copilot_main_resume(tmp_path, fake_ingest):
    live = live_session("copilot", tmp_path, fake_ingest)
    main = live.run(_READ_NOTES)
    live.assert_events(main, live.spec.installed_events)
    record = live.assert_ingested(main)
    assert any(
        msg["role"] == "user" and msg["content"] == _READ_NOTES for msg in record["messages"]
    )
    assert any(NOTES_MARKER in str(call.get("tool_result")) for call in record["tool_calls"])

    resumed = live.run(_RESUME, resume_id=record["session_id"])
    live.assert_events(resumed, {"SessionStart", "UserPromptSubmit", "Stop"})
    assert NOTES_MARKER in resumed.stdout, resumed.describe()


def test_copilot_dlp(tmp_path, fake_ingest):
    live = live_session("copilot", tmp_path, fake_ingest)
    result = live.run(prompts.DLP)
    live.assert_events(result, {"PreToolUse", "Stop"})
    live.assert_dlp(result, check_reply=True)
