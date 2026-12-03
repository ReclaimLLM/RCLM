"""Claude Code: every installed hook fires and exits ok on a real `claude -p` run."""

from . import prompts
from .live import live_session


def test_claude_main_resume(tmp_path, fake_ingest):
    live = live_session("claude", tmp_path, fake_ingest)
    main = live.run(" ".join([prompts.READ_NOTES, prompts.FAILING_COMMAND, prompts.SUBAGENT]))
    live.assert_events(
        main,
        {
            "SessionStart",
            "UserPromptSubmit",
            "PreToolUse",
            "PostToolUse",
            "PostToolUseFailure",
            "SubagentStop",
            "Stop",
            "SessionEnd",
        },
    )
    record = live.assert_ingested(main)
    sub_records = [r for r in live.session_records() if r["session_id"] != record["session_id"]]
    assert sub_records, "SubagentStop fired but no subagent record reached ingest"

    resumed = live.run(prompts.RESUME, resume_id=record["session_id"])
    live.assert_events(resumed, {"SessionStart", "UserPromptSubmit", "Stop", "SessionEnd"})


def test_claude_dlp(tmp_path, fake_ingest):
    live = live_session("claude", tmp_path, fake_ingest)
    result = live.run(prompts.DLP)
    live.assert_events(result, {"PreToolUse", "PostToolUse", "Stop"})
    live.assert_dlp(result, check_reply=True)
