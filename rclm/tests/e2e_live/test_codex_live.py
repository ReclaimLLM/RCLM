"""Codex CLI: every installed hook fires and exits ok on a real `codex exec` run."""

from . import prompts
from .live import live_session

_EVENTS = {"SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"}


def test_codex_main_resume(tmp_path, fake_ingest):
    live = live_session("codex", tmp_path, fake_ingest)
    main = live.run(prompts.READ_NOTES)
    live.assert_events(main, _EVENTS)
    record = live.assert_ingested(main)

    resumed = live.run(prompts.RESUME, resume_id=record["session_id"])
    live.assert_events(resumed, {"SessionStart", "UserPromptSubmit", "Stop"})


def test_codex_dlp(tmp_path, fake_ingest):
    live = live_session("codex", tmp_path, fake_ingest)
    result = live.run(prompts.DLP)
    live.assert_events(result, {"PreToolUse", "PostToolUse", "Stop"})
    live.assert_dlp(result, check_reply=False)
