"""Shared async upload logic used by both rclm-proxy and rclm-wrap."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import aiohttp

from rclm import _config, auth, git_commits
from rclm._endpoints import INGEST_PATH
from rclm._http import create_tcp_connector
from rclm._models import (
    HookSessionRecord,
    ProxyRecord,
    SessionRecord,
)
from rclm.hooks import dlp, git_capture, redaction

_FAILED_UPLOADS_DIR = Path.home() / ".reclaimllm" / "failed_uploads"

logger = logging.getLogger(__name__)

_RETRY_DELAYS = (0.5, 1.0, 2.0)  # seconds, exponential backoff


AnyRecord = ProxyRecord | SessionRecord | HookSessionRecord


class UploadStatus(str, Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    SKIPPED_BY_POLICY = "skipped_by_policy"
    QUARANTINED = "quarantined"
    WITHHELD_BY_DLP = "withheld_by_dlp"
    FAILED = "failed"


@dataclass(frozen=True)
class UploadOutcome:
    status: UploadStatus
    quarantine_path: Path | None = None
    http_status: int | None = None

    @property
    def successful(self) -> bool:
        """Whether the remote upload completed or local policy intentionally skipped it."""
        return self.status in {UploadStatus.UPLOADED, UploadStatus.SKIPPED_BY_POLICY}

    @property
    def cleanup_safe(self) -> bool:
        """Whether the source can be removed without losing the only recoverable copy."""
        return self.successful or self.status in {UploadStatus.QUARANTINED, UploadStatus.QUEUED}


def _to_json(record: AnyRecord) -> str:
    return json.dumps(dataclasses.asdict(record))


def _to_redacted_json(
    record: AnyRecord,
    settings: redaction.RedactionSettings | None = None,
    *,
    dlp_enabled: bool = False,
) -> str:
    payload = _to_json(record)
    if dlp_enabled and isinstance(record, HookSessionRecord) and record.cwd:
        payload = dlp.redact_json_payload(payload, record.cwd)
    return redaction.redact_json_payload(payload, settings)


async def upload(
    record: AnyRecord,
    session: aiohttp.ClientSession,
    *,
    max_retries: int = len(_RETRY_DELAYS),
) -> UploadOutcome:
    """POST record as JSON to configured ReclaimLLM ingest endpoint.

    Retries up to ``max_retries`` times with exponential backoff (default 3).
    Quarantines to ~/.reclaimllm/failed_uploads/ if server URL is unset or all retries fail.
    """
    cfg = _config.load()
    redaction_settings = redaction.load_settings(cfg)
    creds = _config.resolve_credentials(cfg)
    if redaction.should_skip_record(record, redaction_settings):
        if isinstance(record, HookSessionRecord):
            git_capture.ingest_outcome(record.session_id, creds)
        logger.info("rclm upload skipped by local redaction folder filters")
        return UploadOutcome(UploadStatus.SKIPPED_BY_POLICY)

    try:
        payload = _to_redacted_json(
            record,
            redaction_settings,
            dlp_enabled=_config.dlp_enabled(cfg),
        )
    except dlp.DLPRedactionError as exc:
        if isinstance(record, HookSessionRecord):
            git_capture.ingest_outcome(record.session_id, creds)
        logger.error("rclm DLP withheld an unredacted record: %s", exc)
        print(
            f"rclm: DLP withheld session {record.session_id}; no data was uploaded or quarantined",
            file=sys.stderr,
        )
        return UploadOutcome(UploadStatus.WITHHELD_BY_DLP)

    if creds is None:
        print(f"rclm: {auth.AUTH_REQUIRED_MESSAGE}", file=sys.stderr)
        path = _quarantine(record, payload=payload)
        return UploadOutcome(
            UploadStatus.QUARANTINED if path else UploadStatus.FAILED,
            quarantine_path=path,
        )
    url = creds.server_url + INGEST_PATH
    # if len(record.messages) == 0:
    #     logger.warning("Record has empty messages; skipping upload")
    #     return
    from rclm import _device

    headers = {
        "Content-Type": "application/json",
        "X-API-Key": creds.api_key,
        "X-RCLM-Device": _device.device_id(),
    }
    upload_started = time.time()
    scope = None
    if isinstance(record, HookSessionRecord) and not record.is_sync:
        candidate = git_capture.credential_scope(creds)
        try:
            if git_commits.has_edits(record.session_id, candidate):
                scope = candidate
        except Exception:
            logger.debug("Git edit journal unavailable", exc_info=True)
    if scope is not None:
        try:
            uuid.UUID(record.session_id)
        except ValueError:
            body = json.loads(payload)
            original_id = body["session_id"]
            body["session_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"rclm:{scope}:{original_id}"))
            body["extra_fields"].setdefault("original_conversation_id", original_id)
            payload = json.dumps(body)

    delays = _RETRY_DELAYS[:max_retries]
    for attempt, delay in enumerate(delays, start=1):
        try:
            async with session.post(url, data=payload, headers=headers) as resp:
                if 200 <= resp.status < 300:
                    if scope is not None:
                        try:
                            receipt = await resp.json() if resp.status != 202 else None
                        except (AttributeError, TypeError, ValueError, aiohttp.ClientError):
                            receipt = {}
                        git_capture.ingest_outcome(record.session_id, creds, receipt)
                        try:
                            git_commits.clear_session_retry(
                                record.session_id, scope, queued_before=upload_started
                            )
                        except Exception:
                            logger.debug(
                                "Could not clear uploaded Git session retry", exc_info=True
                            )
                    return UploadOutcome(UploadStatus.UPLOADED, http_status=resp.status)
                if resp.status < 500 and resp.status != 429:
                    logger.warning(
                        "rclm upload got %s from server; quarantining",
                        resp.status,
                    )
                    path = _quarantine(record, payload=payload)
                    return UploadOutcome(
                        UploadStatus.QUARANTINED if path else UploadStatus.FAILED,
                        quarantine_path=path,
                        http_status=resp.status,
                    )
                logger.warning(
                    "rclm upload attempt %d/%d got %s; retrying in %.1fs",
                    attempt,
                    len(delays),
                    resp.status,
                    delay,
                )
        except (aiohttp.ClientError, OSError, TimeoutError) as exc:
            logger.warning(
                "rclm upload attempt %d/%d failed: %s; retrying in %.1fs",
                attempt,
                len(delays),
                exc,
                delay,
            )
        await asyncio.sleep(delay)

    if scope is not None:
        try:
            if git_commits.queue_session_retry(record.session_id, scope, payload):
                return UploadOutcome(UploadStatus.QUEUED)
        except Exception:
            logger.debug("Could not queue Git session for retry", exc_info=True)
    logger.error("rclm upload failed after all retries; quarantining record locally")
    path = _quarantine(record, payload=payload)
    return UploadOutcome(
        UploadStatus.QUARANTINED if path else UploadStatus.FAILED,
        quarantine_path=path,
    )


def _quarantine(record: AnyRecord, *, payload: str | None = None) -> Path | None:
    """Write the failed record to ~/.reclaimllm/failed_uploads/ with owner-only permissions.

    Emits a one-line stderr notice pointing to the file. The directory and file
    are created with mode 0o700/0o600 so other local users cannot read them.
    """
    try:
        _FAILED_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        os.chmod(_FAILED_UPLOADS_DIR, 0o700)
        path = _FAILED_UPLOADS_DIR / f"{record.session_id}.json"
        if payload is None:
            cfg = _config.load()
            payload = _to_redacted_json(
                record,
                redaction.load_settings(cfg),
                dlp_enabled=_config.dlp_enabled(cfg),
            )
        temporary = path.with_suffix(path.suffix + ".tmp")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(temporary, path)
        os.chmod(path, 0o600)
        print(
            f"rclm: upload failed; record saved to {path}",
            file=sys.stderr,
        )
        return path
    except Exception as exc:
        print(
            f"rclm: upload failed and could not quarantine record: {exc}",
            file=sys.stderr,
        )
        return None


async def run_upload_worker(queue: asyncio.Queue) -> None:
    """Background asyncio task. Drains the queue and uploads each record."""
    async with aiohttp.ClientSession(connector=create_tcp_connector()) as session:
        while True:
            record = await queue.get()
            if record is None:  # sentinel: shut down
                queue.task_done()
                return
            try:
                await upload(record, session)
            except Exception:
                logger.exception("Unexpected error in upload worker")
            finally:
                queue.task_done()


_session: aiohttp.ClientSession | None = None


async def _get_session() -> aiohttp.ClientSession:
    """Return a persistent module-level ClientSession, creating it if needed."""
    global _session
    if _session is None or _session.closed:
        _session = aiohttp.ClientSession(connector=create_tcp_connector())
    return _session


async def upload_single(
    record: AnyRecord, *, max_retries: int = len(_RETRY_DELAYS)
) -> UploadOutcome:
    """Upload one record, reusing the module-level session."""
    session = await _get_session()
    return await upload(record, session, max_retries=max_retries)


async def close_session() -> None:
    """Close and discard the module-level ClientSession.

    Call this at the end of any asyncio.run() block that used upload_single,
    so aiohttp does not warn about an unclosed session when the event loop exits.
    """
    global _session
    if _session is not None and not _session.closed:
        await _session.close()
    _session = None
