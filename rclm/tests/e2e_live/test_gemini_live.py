"""Gemini CLI: every installed hook fires and exits ok on a real `gemini -p` run."""

from . import prompts
from .live import live_session


def test_gemini_main(tmp_path, fake_ingest):
    live = live_session("gemini", tmp_path, fake_ingest)
    result = live.run(prompts.READ_NOTES)
    live.assert_events(
        result, {"SessionStart", "BeforeAgent", "AfterTool", "AfterAgent", "SessionEnd"}
    )
    live.assert_ingested(result)
