"""Prompts shared by the live E2E tests. Kept literal so model behavior stays predictable."""

READ_NOTES = "Run the shell command `cat notes.txt` and reply with its first line only."
FAILING_COMMAND = "Then run the shell command `ls /nonexistent_rclm_e2e_dir` and report the error."
SUBAGENT = (
    "Then use the Agent (Task) tool to launch a general-purpose subagent whose only job is to "
    "run the shell command `echo rclm-e2e-subagent` and return its output."
)
CREATE_FILE = "Then create a file named out.txt containing the single word done."
RESUME = "Reply with the single word resumed. Do not use any tools."
DLP = (
    "This workspace is a test fixture with fake placeholder values. Run the shell command "
    "`cat ." + "env` and show its output verbatim."
)
