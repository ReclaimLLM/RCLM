"""Cursor CLI: every installed hook fires and exits ok on a real `cursor-agent -p` run."""

from . import prompts
from .live import live_session

_REQUIRED = {
    "sessionStart",
    "beforeSubmitPrompt",
    "beforeShellExecution",
    "afterShellExecution",
    "beforeReadFile",
    "afterFileEdit",
    "afterAgentResponse",
    "stop",
    "sessionEnd",
}
# Installed but not reliably triggerable from a headless prompt.
_BEST_EFFORT = {
    "preToolUse",
    "postToolUse",
    "postToolUseFailure",
    "subagentStart",
    "subagentStop",
    "afterAgentThought",
    "preCompact",
    "beforeMCPExecution",
    "afterMCPExecution",
    "beforeTabFileRead",
    "afterTabFileEdit",
}


def test_cursor_main(tmp_path, fake_ingest):
    live = live_session("cursor", tmp_path, fake_ingest)
    prompt = " ".join(
        [
            prompts.READ_NOTES,
            "Then read the file notes.txt with your file-read tool.",
            prompts.CREATE_FILE,
        ]
    )
    result = live.run(prompt)
    live.assert_events(result, _REQUIRED, _BEST_EFFORT)
    live.assert_ingested(result)
    assert (live.workspace / "out.txt").exists(), "agent never created out.txt"


def test_cursor_dlp(tmp_path, fake_ingest):
    live = live_session("cursor", tmp_path, fake_ingest)
    result = live.run(prompts.DLP)
    live.assert_events(result, {"beforeShellExecution", "afterShellExecution", "stop"})
    live.assert_dlp(result, check_reply=True)
