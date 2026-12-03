# Live E2E hook suite

Runs the **real** Claude Code, Codex, Cursor, Antigravity (`agy`), GitHub Copilot, and Gemini CLIs headless. It checks that rclm hooks fire, that sessions reach ingest, and that DLP removes fake secrets from captured payloads.

## Prerequisites
- Each CLI is installed and logged in. A CLI that isn't on PATH, or reports an auth error, is skipped.
- `rclm-hooks-install` has been run. Preflight fails if a global config lacks any event listed in the installer's `_*_HOOKS_TO_INJECT`.
- Cost: about 2–3 real model calls per client. Claude defaults to `haiku`. Override any model with `RCLM_E2E_MODEL_<CLIENT>=<model>`.

## Run
```bash
cd DC-hooks-proxy
RCLM_E2E_LIVE=1 .venv/bin/python -m pytest rclm/tests/e2e_live -v -p no:logfire
RCLM_E2E_LIVE=1 RCLM_E2E_CLIENTS=claude,codex .venv/bin/python -m pytest rclm/tests/e2e_live -v -p no:logfire
RCLM_E2E_LIVE=1 RCLM_E2E_CLIENTS=copilot .venv/bin/python -m pytest rclm/tests/e2e_live/test_copilot_live.py -v -rs -p no:logfire
```
Without `RCLM_E2E_LIVE=1`, the `*_live.py` tests are skipped. `test_harness.py` always runs.

The Copilot tests use `~/.copilot/hooks/rclm.json`, or `hooks/rclm.json` under `COPILOT_HOME` if set. `rclm-hooks-install --copilot` installs the default config. The test allows the shell to read fixture files with `cat`, including through `rclm-compress` when the configured hooks rewrite the command.

## What it checks
1. **Per-event hook runs.** Every required event has a start and an `ok` end in the hook-run log. A missing end means the CLI timed out or killed the hook. An `err` means the handler raised.
2. **Ingest and resume.** A local fake server (set through `RECLAIMLLM_SERVER_URL`) receives the session with a user message, a tool call, and the `notes.txt` marker. For Claude, it also receives the subagent record and a resumed session. The Copilot test resumes by the ingested session ID and checks that the agent can repeat the marker from its previous reply.
3. **DLP.** The agent tries to read a fake dotenv file in the workspace. The fake key and password must not appear in any ingest payload, whether rclm redacted the read or blocked it. For Claude, Cursor, and Copilot, they must also be absent from the CLI's reply.

The matrix at the end shows, per client × event, one of: `ok xN`, `err`, `unfinished`, `missing`, `not fired` (best-effort events that a prompt can't force), `unverified`, or `not exercised`.

## Which rclm is tested
Hooks run whatever binary the global configs point to (absolute paths written by the installer), probed through that script's interpreter:
- **isolated log:** the build honors `RCLM_HOOK_RUNS_LOG`; each run gets its own log.
- **shared log:** the build has `hook_health` but no override. The suite reads `~/.reclaimllm/hook_runs.log` filtered to the run window, so keep other sessions of that CLI idle.
- **unverified:** the build predates `hook_health` (e.g. 0.1.37). Per-event checks are skipped with a warning; ingest and DLP checks still run.

To test this checkout, install it editable into the interpreter the configs use, for example `/Library/Frameworks/Python.framework/Versions/3.11/bin/pip install -e DC-hooks-proxy`.
