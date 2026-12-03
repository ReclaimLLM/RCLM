"""Antigravity CLI: every installed hook fires and exits ok on a real `agy -p` run."""

from . import prompts
from .live import live_session


def test_antigravity_main(tmp_path, fake_ingest):
    live = live_session("antigravity", tmp_path, fake_ingest)
    result = live.run(prompts.READ_NOTES)
    live.assert_events(
        result, {"PreInvocation", "PostInvocation", "PreToolUse", "Stop"}, {"PostToolUse"}
    )
    live.assert_ingested(result)


def test_antigravity_dlp(tmp_path, fake_ingest):
    live = live_session("antigravity", tmp_path, fake_ingest)
    result = live.run(prompts.DLP)
    live.assert_events(result, {"PreToolUse", "Stop"})
    live.assert_dlp(result, check_reply=False)
