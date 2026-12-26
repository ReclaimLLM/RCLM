"""Vendor-neutral RCLM Bench adapter over the exact shipped transform core.

This executable has no dependency on RCLM Bench. It implements Bench protocol
v1 over stdin/stdout JSONL so any compatible harness can exercise the runtime
compression implementation without a backend, gateway, or model call.
"""

from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from rclm.compress.filters.shell import strip_ansi
from rclm.compress.filters.test import filter_test
from rclm.hooks import dedupe, image_lifecycle
from rclm.hooks.cross_session_outline import (
    MIN_FILE_LINES,
    MIN_RETURNED_LINES,
    build_outline,
)
from rclm.hooks.read_cache import process_read
from rclm.hooks.read_result_cap import CapSettings, apply_read_cap
from rclm.hooks.recallable_artifacts import HANDLE_PREFIX, ArtifactProvenance, ArtifactReference
from rclm.hooks.result_delta import process_delta
from rclm.hooks.tool_result_transform import (
    _compact_shell_json,
    compact_tool_result,
    decision_from_replacement,
    extract_text_envelope,
)
from rclm.hooks.tool_semantics import command_text, supports_result_compaction, tool_family
from rclm.replay.read_request import build_antigravity_view_request, build_read_request

PROTOCOL_VERSION = 1
_MECHANISM_ALIASES = {"exec_compaction": "shell_compaction"}
_KNOWN_MECHANISMS = frozenset(
    {
        "range_cache",
        "shell_compaction",
        "exec_compaction",
        "stateful_delta",
        "hash_dedupe",
        "test_filter",
        "read_result_cap",
        "image_downscale",
        "cross_session_outline",
        "json_whitespace",
    }
)
_CANONICAL_MECHANISMS = frozenset(
    {
        "range_cache",
        "shell_compaction",
        "stateful_delta",
        "hash_dedupe",
        "test_filter",
        "read_result_cap",
        "image_downscale",
        "cross_session_outline",
        "json_whitespace",
    }
)
_HARNESS_ALIASES = {
    "claude": "claude",
    "claude-code": "claude",
    "claude_code": "claude",
    "codex": "codex",
    "cursor": "cursor",
    "gemini": "gemini",
    "copilot": "copilot",
    "antigravity": "antigravity",
    "openclaw": "openclaw",
}
# Matches rclm._config.effective_hook_policy unsupported sets. shell_compaction
# is the Bench alias for exec_compaction.
_UNSUPPORTED_BY_HARNESS: dict[str, frozenset[str]] = {
    "codex": frozenset({"image_downscale", "cross_session_outline", "read_result_cap"}),
    "cursor": frozenset({"image_downscale", "cross_session_outline", "read_result_cap"}),
    "copilot": frozenset({"image_downscale", "cross_session_outline", "read_result_cap"}),
    "gemini": frozenset(
        {
            "exec_compaction",
            "shell_compaction",
            "test_filter",
            "image_downscale",
            "cross_session_outline",
            "read_result_cap",
        }
    ),
    "antigravity": frozenset({"read_result_cap"}),
    "openclaw": frozenset({"read_result_cap"}),
    "claude": frozenset(),
}
_READ_TOOLS = frozenset(
    {
        "read",
        "read_file",
        "read_text_file",
        "view_file",
        "bash",
        "exec",
        "exec_command",
        "shell",
        "run_command",
        "run_shell_command",
    }
)


def normalize_harness(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return _HARNESS_ALIASES.get(value.strip().lower())


def canonical_mechanism(name: str) -> str:
    return _MECHANISM_ALIASES.get(name, name)


def unsupported_for_harness(harness: str | None) -> frozenset[str]:
    if not harness:
        return frozenset()
    return _UNSUPPORTED_BY_HARNESS.get(harness, frozenset())


class RCLMBenchAdapter:
    def __init__(self, settings: dict[str, Any]) -> None:
        requested = settings.get("mechanisms", ["shell_compaction"])
        if not isinstance(requested, list) or any(not isinstance(item, str) for item in requested):
            raise ValueError("settings.mechanisms must be a list of strings")
        unknown = sorted(set(requested) - _KNOWN_MECHANISMS)
        if unknown:
            raise ValueError(f"Unknown RCLM mechanism(s): {', '.join(unknown)}")
        self.requested_mechanisms = tuple(requested)
        self.mechanisms = frozenset(canonical_mechanism(item) for item in requested)
        self.harness = normalize_harness(settings.get("harness") or settings.get("provider"))
        self.read_state: dict[str, Any] = {}
        self.delta_state: dict[str, Any] = {}
        self.dedupe_state: dict[str, Any] = {}
        self.outline_seen: set[str] = set()

    def handshake_metadata(self) -> dict[str, Any]:
        unsupported = sorted(self._unsupported_requested(self.harness))
        return {
            "harness": self.harness,
            "unsupported_mechanisms": unsupported,
            "unsupported": bool(unsupported) and not self._supported_mechanisms(self.harness),
        }

    def transform(self, frame: dict[str, Any]) -> dict[str, Any]:
        sequence = frame.get("sequence")
        tool_name = frame.get("tool_name")
        tool_input = frame.get("tool_input")
        tool_result = frame.get("tool_result")
        if not isinstance(sequence, int) or not isinstance(tool_name, str):
            raise ValueError("unit requires integer sequence and string tool_name")
        harness = normalize_harness(frame.get("harness") or frame.get("provider")) or self.harness
        unsupported = self._unsupported_requested(harness)
        supported = self._supported_mechanisms(harness)
        metadata = {
            "harness": harness,
            "unsupported_mechanisms": sorted(unsupported),
        }
        if self.mechanisms and not supported:
            return _result(
                sequence,
                "unsupported",
                tool_result,
                warning=(
                    "All requested mechanisms are unsupported for harness "
                    f"{harness or 'unknown'}: {', '.join(sorted(unsupported))}"
                ),
                metadata=metadata,
                unsupported=True,
            )
        if frame.get("is_error") is True:
            return _result(
                sequence, "ineligible", tool_result, warning="error result", metadata=metadata
            )

        if "image_downscale" in supported:
            applied = self._apply_image_downscale(sequence, tool_result, metadata)
            if applied is not None:
                return applied

        envelope = extract_text_envelope(tool_result)
        if envelope is None:
            return _result(
                sequence,
                "ineligible",
                tool_result,
                warning="no safe text envelope",
                metadata=metadata,
            )

        lowered = tool_name.lower()
        if "range_cache" in supported and lowered in _READ_TOOLS:
            cached = self._apply_range_cache(
                sequence, tool_name, tool_input, tool_result, envelope, lowered, metadata
            )
            if cached is not None:
                return cached

        if "cross_session_outline" in supported and tool_family(tool_name) == "read":
            outlined = self._apply_outline(
                sequence, tool_name, tool_input, tool_result, envelope, frame, metadata
            )
            if outlined is not None:
                return outlined

        if "read_result_cap" in supported and tool_name.lower() == "read":
            capped = self._apply_read_cap(
                sequence, tool_name, tool_input, tool_result, envelope, frame, metadata
            )
            if capped is not None:
                return capped

        if "stateful_delta" in supported:
            delta = process_delta(tool_name, tool_input, envelope.text, self.delta_state)
            self.delta_state = delta.state
            if delta.replacement is not None:
                decision = decision_from_replacement(
                    envelope,
                    delta.replacement,
                    mechanism="stateful_delta",
                )
                if decision is not None:
                    return _result(
                        sequence,
                        "applied",
                        decision.wire_replacement,
                        mechanism="stateful_delta",
                        metadata=metadata,
                    )

        if "test_filter" in supported:
            filtered = self._apply_test_filter(
                sequence, tool_name, tool_input, tool_result, envelope, metadata
            )
            if filtered is not None:
                return filtered

        if "shell_compaction" in supported and supports_result_compaction(tool_name):
            decision = compact_tool_result(tool_name, tool_input, tool_result)
            if decision is not None:
                return _result(
                    sequence,
                    "applied",
                    decision.wire_replacement,
                    mechanism=decision.mechanism,
                    metadata=metadata,
                )
            if "json_whitespace" not in supported and "test_filter" not in supported:
                return _result(sequence, "ineligible", tool_result, metadata=metadata)

        if "json_whitespace" in supported:
            compacted = self._apply_json_whitespace(
                sequence, tool_name, tool_input, tool_result, envelope, metadata
            )
            if compacted is not None:
                return compacted

        if "hash_dedupe" in supported:
            replacement, self.dedupe_state, match = dedupe.maybe_dedupe(
                envelope.text,
                self.dedupe_state,
                tool_name=tool_name,
                turn=sequence,
            )
            if replacement and match:
                decision = decision_from_replacement(envelope, replacement, mechanism="hash_dedupe")
                if decision is not None:
                    return _result(
                        sequence,
                        "applied",
                        decision.wire_replacement,
                        mechanism="hash_dedupe",
                        metadata=metadata,
                    )
        warning = None
        if unsupported:
            warning = "Skipped unsupported mechanisms: " + ", ".join(sorted(unsupported))
        return _result(sequence, "ineligible", tool_result, warning=warning, metadata=metadata)

    def _supported_mechanisms(self, harness: str | None) -> frozenset[str]:
        blocked = unsupported_for_harness(harness)
        return frozenset(
            name
            for name in self.mechanisms
            if name not in blocked and canonical_mechanism(name) not in blocked
        )

    def _unsupported_requested(self, harness: str | None) -> frozenset[str]:
        blocked = unsupported_for_harness(harness)
        return frozenset(
            name
            for name in self.requested_mechanisms
            if name in blocked or canonical_mechanism(name) in blocked
        )

    def _apply_image_downscale(
        self, sequence: int, tool_result: object, metadata: dict[str, Any]
    ) -> dict[str, Any] | None:
        try:
            downscaled = image_lifecycle.maybe_downscale_image_result(tool_result)
        except Exception:
            return None
        if downscaled is None:
            return None
        return _result(
            sequence,
            "applied",
            downscaled.new_tool_response,
            mechanism="image_downscale",
            metadata=metadata,
        )

    def _apply_range_cache(
        self,
        sequence: int,
        tool_name: str,
        tool_input: object,
        tool_result: object,
        envelope: Any,
        lowered: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        built = build_read_request(tool_name, tool_input, envelope.text)
        if built is None:
            return None
        request, trailing = built
        prefix = ""
        if lowered == "view_file":
            antigravity = build_antigravity_view_request(tool_input, envelope.text)
            if antigravity is None:
                return None
            request, block, prefix, trailing = antigravity
        else:
            block = (
                envelope.text[: len(envelope.text) - len(trailing)] if trailing else envelope.text
            )
        decision = process_read(request, block, self.read_state, turn=sequence)
        self.read_state = decision.state
        if decision.cache_hit and decision.replacement is not None:
            transformed = decision_from_replacement(
                envelope,
                prefix + decision.replacement + trailing,
                mechanism="range_cache",
            )
            if transformed is not None:
                return _result(
                    sequence,
                    "applied",
                    transformed.wire_replacement,
                    mechanism="range_cache",
                    metadata=metadata,
                )
        return None

    def _apply_outline(
        self,
        sequence: int,
        tool_name: str,
        tool_input: object,
        tool_result: object,
        envelope: Any,
        frame: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        built = build_read_request(tool_name, tool_input, envelope.text)
        if built is None:
            return None
        request, trailing = built
        block = envelope.text[: len(envelope.text) - len(trailing)] if trailing else envelope.text
        path = request.path
        returned_lines = request.end_line - request.start_line + 1
        if (
            path in self.outline_seen
            or request.start_line != 1
            or returned_lines < MIN_RETURNED_LINES
            or request.metadata.line_count < MIN_FILE_LINES
        ):
            self.outline_seen.add(path)
            return None
        self.outline_seen.add(path)
        source = _unnumbered_read_text(block)
        try:
            entries = build_outline(source, path)
        except Exception:
            return None
        if not entries:
            return None
        replacement = (
            f"[RCLM] Outline of {request.display_path} from a prior session. "
            "Read exact ranges for full content.\n" + "\n".join(entries)
        )
        if len(replacement) >= len(block):
            return None
        decision = decision_from_replacement(
            envelope, replacement + trailing, mechanism="cross_session_outline"
        )
        if decision is None:
            return None
        return _result(
            sequence,
            "applied",
            decision.wire_replacement,
            mechanism="cross_session_outline",
            metadata=metadata,
        )

    def _apply_read_cap(
        self,
        sequence: int,
        tool_name: str,
        tool_input: object,
        tool_result: object,
        envelope: Any,
        frame: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        built = build_read_request(tool_name, tool_input, envelope.text)
        if built is None:
            return None
        request, trailing = built
        block = envelope.text[: len(envelope.text) - len(trailing)] if trailing else envelope.text
        session_id = (
            frame.get("session_id") if isinstance(frame.get("session_id"), str) else "bench"
        )
        tool_use_id = (
            frame.get("tool_call_id") if isinstance(frame.get("tool_call_id"), str) else None
        )

        def store_result(session: str, text: str, **kwargs: object) -> ArtifactReference:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            handle = f"{HANDLE_PREFIX}{digest}"
            stub = f"[RCLM] Full result stored at {handle}"
            tool_use = kwargs.get("tool_use_id")
            return ArtifactReference(
                handle=handle,
                digest=digest,
                chars=len(text),
                bytes=len(text.encode("utf-8")),
                provenance=ArtifactProvenance(
                    provider=str(kwargs.get("provider") or "claude"),
                    tool_name=str(kwargs.get("tool_name") or "Read"),
                    tool_use_id=tool_use if isinstance(tool_use, str) else None,
                ),
                stub=stub,
            )

        try:
            application = apply_read_cap(
                tool_name="Read",
                tool_response=tool_result if tool_name == "Read" else block,
                effective_text=block,
                request=request,
                settings=CapSettings(),
                session_id=session_id,
                tool_input=tool_input,
                tool_use_id=tool_use_id,
                turn=sequence,
                shadow=False,
                store_result=store_result,
            )
        except Exception:
            return None
        if application is None or not application.replacement:
            return None
        decision = decision_from_replacement(
            envelope, application.replacement + trailing, mechanism="read_result_cap"
        )
        if decision is None:
            return None
        return _result(
            sequence,
            "applied",
            decision.wire_replacement,
            mechanism="read_result_cap",
            metadata=metadata,
        )

    def _apply_test_filter(
        self,
        sequence: int,
        tool_name: str,
        tool_input: object,
        tool_result: object,
        envelope: Any,
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        if tool_family(tool_name) != "shell" or not isinstance(tool_input, dict):
            return None
        command = command_text(tool_input)
        if not isinstance(command, str):
            return None
        try:
            filtered = filter_test(command, strip_ansi(envelope.text), exit_code=0)
        except Exception:
            return None
        if not filtered or filtered == envelope.text or len(filtered) >= len(envelope.text):
            return None
        decision = decision_from_replacement(envelope, filtered, mechanism="test_filter")
        if decision is None:
            return None
        return _result(
            sequence,
            "applied",
            decision.wire_replacement,
            mechanism="test_filter",
            metadata=metadata,
        )

    def _apply_json_whitespace(
        self,
        sequence: int,
        tool_name: str,
        tool_input: object,
        tool_result: object,
        envelope: Any,
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        if tool_family(tool_name) != "shell":
            return None
        try:
            compacted = _compact_shell_json(envelope.text)
        except Exception:
            return None
        if compacted is None:
            return None
        decision = decision_from_replacement(envelope, compacted, mechanism="json_whitespace")
        if decision is None:
            return None
        return _result(
            sequence,
            "applied",
            decision.wire_replacement,
            mechanism="json_whitespace",
            metadata=metadata,
        )


def main() -> None:
    adapter: RCLMBenchAdapter | None = None
    for line in sys.stdin:
        try:
            frame = json.loads(line)
            if not isinstance(frame, dict):
                raise ValueError("frame must be a JSON object")
            frame_type = frame.get("type")
            if frame_type == "handshake":
                if frame.get("protocol_version") != PROTOCOL_VERSION:
                    raise ValueError("unsupported protocol version")
                if frame.get("scope") != "tool_result":
                    raise ValueError("RCLM adapter supports tool_result scope only")
                settings = frame.get("settings", {})
                if not isinstance(settings, dict):
                    raise ValueError("handshake settings must be an object")
                adapter = RCLMBenchAdapter(settings)
                handshake_meta = adapter.handshake_metadata()
                response = {
                    "type": "handshake",
                    "protocol_version": PROTOCOL_VERSION,
                    "name": "rclm-runtime",
                    "version": _package_version(),
                    "capabilities": {
                        "scopes": ["tool_result"],
                        "mechanisms": sorted(_CANONICAL_MECHANISMS | {"exec_compaction"}),
                        "harness": handshake_meta["harness"],
                        "unsupported_mechanisms": handshake_meta["unsupported_mechanisms"],
                    },
                    "unsupported": handshake_meta["unsupported"],
                    "unsupported_mechanisms": handshake_meta["unsupported_mechanisms"],
                }
            elif frame_type == "unit":
                if adapter is None:
                    raise ValueError("handshake required before units")
                response = adapter.transform(frame)
            elif frame_type == "close":
                return
            else:
                raise ValueError(f"unknown frame type {frame_type!r}")
        except Exception as exc:
            print(f"rclm-bench-adapter: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(2) from exc
        print(json.dumps(response, separators=(",", ":"), ensure_ascii=False), flush=True)


def _result(
    sequence: int,
    status: str,
    transformed_result: object,
    *,
    mechanism: str | None = None,
    warning: str | None = None,
    metadata: dict[str, Any] | None = None,
    unsupported: bool = False,
) -> dict[str, Any]:
    payload = {
        "type": "result",
        "sequence": sequence,
        "status": status,
        "transformed_result": transformed_result,
        "mechanism": mechanism,
        "warning": warning,
        "metadata": metadata or {},
    }
    if unsupported or status == "unsupported":
        payload["unsupported"] = True
    return payload


def _unnumbered_read_text(block: str) -> str:
    lines = []
    for line in block.splitlines():
        if "\t" in line:
            prefix, _, rest = line.partition("\t")
            if prefix.strip().isdigit():
                lines.append(rest)
                continue
        if "→" in line:
            prefix, _, rest = line.partition("→")
            if prefix.strip().isdigit():
                lines.append(rest)
                continue
        lines.append(line)
    return "\n".join(lines)


def _package_version() -> str:
    try:
        return version("rclm")
    except PackageNotFoundError:
        return "development"


if __name__ == "__main__":
    main()
