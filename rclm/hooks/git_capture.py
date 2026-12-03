"""Translate successful native edit receipts into local Git evidence."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from rclm import _config
from rclm.hooks import redaction

logger = logging.getLogger(__name__)


def credential_scope(creds: _config.Credentials) -> str:
    return hashlib.sha256(f"{creds.server_url}\0{creds.api_key}".encode()).hexdigest()


def capture_edit(session_id, cwd, path, before, after, *, timestamp=None):
    if not session_id or session_id == "unknown" or not isinstance(path, str) or not path:
        return
    if not cwd and not Path(path).is_absolute():
        return
    if before == after or any(v is not None and not isinstance(v, str) for v in (before, after)):
        return
    try:
        from rclm.git_commits import record_edit

        cfg = _config.load()
        creds = _config.resolve_credentials(cfg)
        if not creds:
            return
        candidate = Path(cwd or ".") / path
        if candidate.is_symlink():
            return
        target = candidate.resolve()
        settings = redaction.load_settings(cfg)
        if redaction.should_skip_record(SimpleNamespace(cwd=str(target)), settings):
            return
        observed_at = None
        if timestamp:
            observed_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
        record_edit(
            session_id,
            cwd or str(target.parent),
            str(target),
            before,
            after,
            credential_scope(creds),
            observed_at=observed_at,
        )
    except Exception:
        logger.debug("Git edit evidence unavailable", exc_info=True)


def capture_tool(session_id, cwd, name, inputs, response):
    if not isinstance(inputs, dict):
        return
    if isinstance(response, dict) and (
        response.get("error")
        or response.get("is_error")
        or response.get("success") is False
        or response.get("resultType") in ("failure", "error")
    ):
        return
    if isinstance(response, str) and response.lstrip().lower().startswith(("error:", "failed:")):
        return
    path = (
        inputs.get("file_path")
        or inputs.get("path")
        or inputs.get("TargetFile")
        or inputs.get("Path")
    )
    if name in ("Edit", "MultiEdit", "replace", "edit_file", "replace_file_content", "str_replace"):
        edits = inputs.get("edits", [inputs])
        if isinstance(edits, list):
            for edit in edits:
                if isinstance(edit, dict):
                    before = edit.get(
                        "old_string",
                        edit.get("TargetContent", edit.get("Target", edit.get("old_str"))),
                    )
                    after = edit.get(
                        "new_string",
                        edit.get(
                            "ReplacementContent", edit.get("Replacement", edit.get("new_str"))
                        ),
                    )
                    if isinstance(before, str) and isinstance(after, str):
                        capture_edit(session_id, cwd, path, before, after)
    elif name in ("Write", "write_file", "create") and isinstance(response, dict):
        content = inputs.get("content", inputs.get("file_text"))
        original = response.get("originalFile")
        if isinstance(content, str) and (
            response.get("type") == "create" or isinstance(original, str)
        ):
            capture_edit(session_id, cwd, path, original, content)


def ingest_outcome(session_id, creds, receipt=None):
    """Only an acknowledged, persisted parent can unlock evidence uploads."""
    if not creds:
        return
    try:
        from rclm import git_commits

        scope = credential_scope(creds)
        if receipt is None:
            git_commits.discard(session_id, scope)
        elif isinstance(receipt, dict) and receipt.get("blob_key") and receipt.get("session_id"):
            git_commits.acknowledge(session_id, receipt["session_id"], scope)
    except Exception:
        logger.debug("Git capture acknowledgement unavailable", exc_info=True)
