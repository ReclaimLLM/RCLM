"""Scheduled reconciliation of locally observed native edits and Git commits."""

from __future__ import annotations

import json
import os
import platform
import plistlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from rclm import _config, _device
from rclm._endpoints import INGEST_PATH
from rclm._http import create_ssl_context
from rclm.hooks import dlp, redaction
from rclm.hooks.git_capture import credential_scope, ingest_outcome

_LABEL = "com.reclaimllm.git-commits"
_UNIT = "rclm-git-commits"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def run_once() -> None:
    from rclm import git_commits

    cfg = _config.load()
    creds = _config.resolve_credentials(cfg)
    if not creds:
        return
    settings = redaction.load_settings(cfg)
    scope = credential_scope(creds)
    opener = build_opener(_NoRedirect(), HTTPSHandler(context=create_ssl_context()))

    headers = {
        "Content-Type": "application/json",
        "X-API-Key": creds.api_key,
        "X-RCLM-Device": _device.device_id(),
    }

    def request(path, payload):
        return Request(creds.server_url.rstrip("/") + path, data=payload.encode(), headers=headers)

    for retry in git_commits.session_retries(scope):
        payload = retry["payload"]
        record = SimpleNamespace(**json.loads(payload))
        session_id = retry["session"]
        if redaction.should_skip_record(record, settings):
            git_commits.discard(session_id, scope)
            continue
        try:
            if _config.dlp_enabled(cfg) and record.cwd:
                payload = dlp.redact_json_payload(payload, record.cwd)
            payload = redaction.redact_json_payload(payload, settings)
            with opener.open(request(INGEST_PATH, payload), timeout=10) as response:
                receipt = json.load(response) if response.status != 202 else None
                if receipt is not None and not (
                    receipt.get("session_id") and receipt.get("blob_key")
                ):
                    continue
                ingest_outcome(session_id, creds, receipt)
        except dlp.DLPRedactionError:
            git_commits.discard(session_id, scope)
            continue
        except HTTPError as exc:
            if exc.code not in (400, 409, 410, 422):
                break
            git_commits.discard(session_id, scope)
            continue
        except (OSError, URLError, ValueError):
            break
        git_commits.clear_session_retry(session_id, scope, queued_before=retry["queued"])

    def send(link):
        req = request("/api/ingest/git-commits", json.dumps(link))
        try:
            with opener.open(req, timeout=5) as resp:
                return 200 <= resp.status < 300
        except HTTPError as exc:
            return exc.code in (409, 410, 422)
        except (OSError, URLError):
            return False

    git_commits.run_pending(
        scope,
        send,
        allowed_path=lambda path: (
            not redaction.should_skip_record(SimpleNamespace(cwd=str(path)), settings)
        ),
    )


def _run(*args: str, check=True):
    subprocess.run(args, check=check, capture_output=True, timeout=20)


def configure_timer(*, remove: bool = False) -> None:
    system = platform.system()
    args = [sys.executable, "-m", "rclm.git_worker"]
    if system == "Darwin":
        path = Path.home() / "Library" / "LaunchAgents" / f"{_LABEL}.plist"
        if path.exists():
            _run("launchctl", "bootout", f"gui/{os.getuid()}/{_LABEL}", check=False)
        if remove:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            plistlib.dumps(
                {
                    "Label": _LABEL,
                    "ProgramArguments": args,
                    "RunAtLoad": True,
                    "StartInterval": 60,
                }
            )
        )
        _run("launchctl", "bootstrap", f"gui/{os.getuid()}", str(path))
    elif system == "Linux":
        base = Path.home() / ".config" / "systemd" / "user"
        timer, service = (base / f"{_UNIT}.{suffix}" for suffix in ("timer", "service"))
        if remove:
            if timer.exists():
                _run("systemctl", "--user", "disable", "--now", timer.name, check=False)
            timer.unlink(missing_ok=True)
            service.unlink(missing_ok=True)
            _run("systemctl", "--user", "daemon-reload", check=False)
            return
        base.mkdir(parents=True, exist_ok=True)
        executable = (
            sys.executable.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("%", "%%")
            .replace("$", "$$")
        )
        service.write_text(
            f'[Service]\nType=oneshot\nExecStart="{executable}" -m rclm.git_worker\n'
        )
        timer.write_text(
            "[Timer]\nOnStartupSec=1min\nOnUnitInactiveSec=1min\nAccuracySec=10s\n"
            "[Install]\nWantedBy=timers.target\n"
        )
        _run("systemctl", "--user", "daemon-reload")
        _run("systemctl", "--user", "enable", "--now", timer.name)
    elif system == "Windows":
        if remove:
            _run("schtasks", "/Delete", "/TN", _LABEL, "/F", check=False)
        else:
            _run(
                "schtasks",
                "/Create",
                "/TN",
                _LABEL,
                "/SC",
                "MINUTE",
                "/MO",
                "1",
                "/TR",
                subprocess.list2cmdline(args),
                "/IT",
                "/F",
            )
    else:
        raise ValueError(f"Unsupported Git observation scheduler on {system}")


def provision(*, remove: bool = False) -> None:
    try:
        configure_timer(remove=remove)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"rclm: Git commit observer scheduler unavailable: {exc}", file=sys.stderr)


if __name__ == "__main__":
    run_once()
