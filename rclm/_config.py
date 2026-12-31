"""Shared access to ~/.reclaimllm/config.json.

Written by rclm-hooks-install; read by the uploader at upload time.
Env vars RECLAIMLLM_SERVER_URL / RECLAIMLLM_API_KEY always take precedence.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

CONFIG_PATH = Path.home() / ".reclaimllm" / "config.json"
DEFAULT_DLP_ENABLED = True

DEFAULT_COMPRESSION_CONFIG = {
    "enabled": True,
    "dedupe": False,
    "test_filter": True,
    "min_dedupe_chars": 500,
    "test_filter_max_chars": 8_000,
}

_POLICY_MODES = frozenset({"off", "observe", "enforce"})
# Pinned against server/enterprise/hook_policy.py by tests on both sides.
COMPRESSION_MECHANISMS = (
    "exec_compaction",
    "test_filter",
    "range_cache",
    "hash_dedupe",
    "image_downscale",
    "cross_session_outline",
    "read_result_cap",
)


@dataclass(frozen=True)
class EffectiveHookPolicy:
    force_compression_enforcement: bool
    policy_version: int
    mechanisms: dict[str, dict[str, object]]
    legacy_shadow: bool
    allow_member_overrides: bool = False

    def enabled(self, mechanism: str) -> bool:
        value = self.mechanisms.get(mechanism) or {}
        return bool(value.get("enabled"))

    def shadow_for(self, mechanism: str) -> bool:
        value = self.mechanisms.get(mechanism) or {}
        return value.get("mode") != "enforce"

    def snapshot(self) -> dict:
        return {
            "force_compression_enforcement": self.force_compression_enforcement,
            "policy_version": self.policy_version,
            "allow_member_overrides": self.allow_member_overrides,
            "mechanisms": self.mechanisms,
        }


def _local_outline_mode(cfg: dict) -> str:
    """Local cross-session outline setting: off, observe (default) or enforce."""
    value = cfg.get("cross_session_outline", "observe")
    return value if value in _POLICY_MODES else "observe"


def _local_image_mode(cfg: dict) -> str:
    """Local image downscale: the --image-lifecycle flag maps to enforce, else off."""
    return "enforce" if cfg.get("image_lifecycle", False) else "off"


def member_overrides(cfg: dict) -> dict[str, str]:
    """Valid per-mechanism member modes from config.json ``compression_overrides``."""
    raw = cfg.get("compression_overrides")
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if k in COMPRESSION_MECHANISMS and v in _POLICY_MODES}


def _local_read_result_cap_mode(cfg: dict) -> str:
    """Local Read-result cap: off (default), observe or enforce."""
    value = cfg.get("read_result_cap", "off")
    return value if value in _POLICY_MODES else "off"


def read_result_cap_settings(cfg: dict | None = None) -> dict:
    """Return validated Read-cap limits, falling back to the v1 defaults."""
    cfg = cfg if cfg is not None else load()
    tokens = cfg.get("read_result_cap_tokens", 4000)
    head_ratio = cfg.get("read_result_cap_head_ratio", 0.7)
    min_saved = cfg.get("read_result_cap_min_saved_tokens", 500)
    if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 1:
        tokens = 4000
    if (
        not isinstance(head_ratio, (int, float))
        or isinstance(head_ratio, bool)
        or not 0 < float(head_ratio) < 1
    ):
        head_ratio = 0.7
    else:
        head_ratio = float(head_ratio)
    if not isinstance(min_saved, int) or isinstance(min_saved, bool) or min_saved < 0:
        min_saved = 500
    return {
        "tokens": tokens,
        "head_ratio": head_ratio,
        "min_saved_tokens": min_saved,
    }


def effective_hook_policy(
    cfg: dict | None = None, *, provider: str | None = None
) -> EffectiveHookPolicy:
    """Resolve local feature switches and the cached org policy once.

    Hooks remain network-free. SessionStart refreshes ``org_hook_policy`` in
    config.json; every provider consumes the same explicit snapshot here.
    """
    cfg = cfg or load()
    compression = compression_config(cfg)
    remote = cfg.get("org_hook_policy")
    remote = remote if isinstance(remote, dict) else {}
    force = bool(remote.get("force_compression_enforcement", False))
    legacy_shadow = bool(cfg.get("shadow_mode", False)) and not force
    raw_modes = remote.get("compression_modes")
    raw_modes = raw_modes if isinstance(raw_modes, dict) else {}

    local_enabled = {
        "exec_compaction": bool(compression["enabled"]),
        "hash_dedupe": bool(compression["dedupe"]),
        "test_filter": bool(compression["enabled"] and compression["test_filter"]),
        "range_cache": bool(cfg.get("read_cache", False)),
        "image_downscale": bool(cfg.get("image_lifecycle", False)),
        "cross_session_outline": _local_outline_mode(cfg) != "off",
        "read_result_cap": _local_read_result_cap_mode(cfg) != "off",
    }
    # Lossy mechanisms that must be opted into explicitly: they default to
    # observe and are not switched on by force_compression_enforcement.
    explicit_enforce = {
        "image_downscale": _local_image_mode(cfg),
        "cross_session_outline": _local_outline_mode(cfg),
        "read_result_cap": _local_read_result_cap_mode(cfg),
    }
    mechanisms: dict[str, dict[str, object]] = {}
    unsupported = {
        # Current Codex hooks support PreToolUse.updatedInput and model-visible
        # PostToolUse feedback replacement. Binary image replacement still has
        # no supported non-text contract.
        # The cross-session outline and Read-result cap replace native Read
        # output, which only the Claude handler wires up today.
        "codex": {"image_downscale", "cross_session_outline", "read_result_cap"},
        "cursor": {"image_downscale", "cross_session_outline", "read_result_cap"},
        "gemini": {
            "exec_compaction",
            "test_filter",
            "image_downscale",
            "cross_session_outline",
            "read_result_cap",
        },
        "copilot": {"image_downscale", "cross_session_outline", "read_result_cap"},
        "antigravity": {"read_result_cap"},
        "openclaw": {"read_result_cap"},
    }.get(provider or "", set())
    # No org policy at all (personal use) behaves like "overrides allowed".
    overrides_allowed = bool(remote.get("allow_member_overrides", False)) or not remote
    overrides = member_overrides(cfg) if overrides_allowed else {}
    for name, enabled in local_enabled.items():
        supported = name not in unsupported
        configured_mode = raw_modes.get(name)
        if configured_mode not in _POLICY_MODES:
            configured_mode = None
        member_mode = overrides.get(name)
        if member_mode:
            mode, source = member_mode, "member"
        elif overrides_allowed and not enabled:
            mode, source = "off", "local"
        elif configured_mode and remote:
            mode, source = configured_mode, "org"
        else:
            source = "local"
            if not enabled:
                mode = "off"
            elif name in explicit_enforce:
                mode = "observe" if legacy_shadow else explicit_enforce[name]
            elif force:
                mode = "enforce"
            else:
                mode = "observe" if legacy_shadow else "enforce"
        if not supported and mode != "off":
            mode, source = "observe", "provider"
        mechanisms[name] = {
            "enabled": mode != "off",
            "mode": mode,
            "supported": supported,
            "source": source,
        }

    version = remote.get("policy_version", 0)
    return EffectiveHookPolicy(
        force_compression_enforcement=force,
        policy_version=version if isinstance(version, int) and version >= 0 else 0,
        mechanisms=mechanisms,
        legacy_shadow=legacy_shadow,
        allow_member_overrides=overrides_allowed and bool(remote),
    )


def load() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def resolved_server_url(cfg: dict | None = None) -> str:
    """Resolve the server URL: RECLAIMLLM_SERVER_URL env var, else config.json."""
    cfg = cfg if cfg is not None else load()
    value = (os.environ.get("RECLAIMLLM_SERVER_URL") or cfg.get("server_url") or "").strip()
    return value.rstrip("/")


def resolved_api_key(cfg: dict | None = None) -> str:
    """Resolve the API key: RECLAIMLLM_API_KEY env var, else config.json."""
    cfg = cfg if cfg is not None else load()
    return (os.environ.get("RECLAIMLLM_API_KEY") or cfg.get("api_key") or "").strip()


def dlp_enabled(cfg: dict | None = None) -> bool:
    """Resolve DLP: org dlp_required wins unless an unexpired exception applies."""
    cfg = cfg if cfg is not None else load()
    local = bool(cfg.get("dlp", DEFAULT_DLP_ENABLED))
    remote = cfg.get("org_hook_policy")
    remote = remote if isinstance(remote, dict) else {}
    if not remote.get("dlp_required"):
        return local
    return not _has_active_dlp_exception(remote)


def dlp_local_setting(cfg: dict | None = None) -> bool:
    cfg = cfg if cfg is not None else load()
    return bool(cfg.get("dlp", DEFAULT_DLP_ENABLED))


def _has_active_dlp_exception(remote: dict) -> bool:
    from datetime import datetime, timezone

    exceptions = remote.get("dlp_exceptions")
    if not isinstance(exceptions, list):
        return False
    now = datetime.now(timezone.utc)
    for item in exceptions:
        if not isinstance(item, dict):
            continue
        raw = item.get("expires_at")
        if not raw:
            continue
        try:
            exp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            continue
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if exp > now:
            return True
    return False


@dataclass(frozen=True)
class Credentials:
    server_url: str
    api_key: str


def resolve_credentials(cfg: dict | None = None) -> Credentials | None:
    """Resolve both credentials at once. None if either is missing.

    Single source of truth for the env-wins-over-config precedence documented
    above — callers that need per-field error messages (e.g. "server URL not
    configured" vs. "API key not configured") should call resolved_server_url
    / resolved_api_key individually instead.
    """
    cfg = cfg if cfg is not None else load()
    server_url = resolved_server_url(cfg)
    api_key = resolved_api_key(cfg)
    if not server_url or not api_key:
        return None
    return Credentials(server_url=server_url, api_key=api_key)


def compression_config(cfg: dict | None = None) -> dict:
    """Return nested compression settings with flat-key compatibility.

    Existing installations used ``compress``, ``dedupe``, and
    ``compression_thresholds`` at the top level. Read them only as fallbacks;
    new installs persist the single ``compression`` object.
    """
    cfg = cfg or load()
    nested = cfg.get("compression")
    result = dict(DEFAULT_COMPRESSION_CONFIG)
    if isinstance(nested, dict):
        result.update({key: value for key, value in nested.items() if key in result})
        return result
    result["enabled"] = bool(cfg.get("compress", result["enabled"]))
    result["dedupe"] = bool(cfg.get("dedupe", result["dedupe"]))
    thresholds = cfg.get("compression_thresholds")
    if isinstance(thresholds, dict):
        for key in ("min_dedupe_chars", "test_filter_max_chars"):
            if key in thresholds:
                result[key] = thresholds[key]
    return result


def save(server_url: str, api_key: str, **extra: object) -> None:
    existing = load()
    if "compression" in extra:
        for key in ("compress", "dedupe", "compression_thresholds"):
            existing.pop(key, None)
    existing.update({"server_url": server_url, "api_key": api_key, **extra})
    _write_private_config(existing)


def patch(**fields: object) -> None:
    """Update specific fields in config.json without requiring server_url/api_key.

    Used by the update checker to persist last_update_check and latest_version.
    """
    existing = load()
    existing.update(fields)
    _write_private_config(existing)


def _write_private_config(data: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(CONFIG_PATH.parent, 0o700)
    temporary = CONFIG_PATH.with_suffix(CONFIG_PATH.suffix + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2))
        os.replace(temporary, CONFIG_PATH)
        os.chmod(CONFIG_PATH, 0o600)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
