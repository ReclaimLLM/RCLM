"""Append-only cap for large native Claude Code Read results.

The cap rewrites a Read only when that result first enters context. Later
requests then read the smaller text from the prompt cache. Failures return
None so the handler can pass the original result through.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

from rclm.hooks._analytics import estimate_tokens, mechanism_saving_event
from rclm.hooks.read_cache import ReadRequest
from rclm.hooks.recallable_artifacts import (
    HANDLE_PREFIX,
    ArtifactProvenance,
    ArtifactReference,
    build_stub,
)
from rclm.hooks.tool_result_transform import extract_tool_text_envelope

MECHANISM = "read_result_cap"
STATE_VERSION = 1
MARKER_STUB_RESERVE_TOKENS = 150
MAX_CAP_RECORDS = 200
_HANDLE_MARK = "rclm://artifact/sha256/"
_RCLM_MARK = "[RCLM]"
_DLP_WITHHELD_PREFIX = "[rclm DLP] Output withheld"


@dataclass(frozen=True)
class CapSettings:
    tokens: int = 4000
    head_ratio: float = 0.7
    min_saved_tokens: int = 500


@dataclass(frozen=True)
class CapDecision:
    text: str
    omitted_start_line: int
    omitted_end_line: int
    raw_tokens: int
    capped_tokens: int


@dataclass(frozen=True)
class CapApplication:
    replacement: str | None
    events: tuple[dict, ...]
    handle: str | None
    omitted_start_line: int | None
    omitted_end_line: int | None
    applied: bool
    record: dict | None


def empty_state() -> dict:
    return {"version": STATE_VERSION, "caps": []}


def line_count(content: str) -> int:
    if not content:
        return 0
    return sum(1 for _ in io.StringIO(content))


def withheld_by_dlp(text: str) -> bool:
    return isinstance(text, str) and text.startswith(_DLP_WITHHELD_PREFIX)


def envelope_accepts(tool_response: object, effective_text: str) -> bool:
    envelope = extract_tool_text_envelope("Read", tool_response)
    return envelope is not None and envelope.text == effective_text


def build_capped_text(
    content: str,
    request: ReadRequest,
    settings: CapSettings,
    *,
    stub: str,
) -> CapDecision | None:
    """Keep head and tail lines and insert a recall marker plus artifact stub."""
    raw_tokens = estimate_tokens(content)
    if raw_tokens <= settings.tokens:
        return None
    lines = content.splitlines(keepends=True)
    if len(lines) < 3:
        return None

    content_budget = settings.tokens - MARKER_STUB_RESERVE_TOKENS
    if content_budget < 2:
        return None
    head_budget = max(1, int(content_budget * settings.head_ratio))
    tail_budget = max(1, content_budget - head_budget)

    head = _take_lines(lines, head_budget, from_start=True, reserved_tail=1)
    tail = _take_lines(lines, tail_budget, from_start=False, reserved_head=len(head))
    if not head or not tail or len(head) + len(tail) >= len(lines):
        return None

    omitted_start = request.start_line + len(head)
    omitted_end = request.end_line - len(tail)
    if omitted_start > omitted_end:
        return None

    marker = (
        f"[RCLM] Lines {omitted_start}-{omitted_end} of {request.display_path} "
        f"omitted by read cap. Read {request.display_path} with offset "
        f"{omitted_start - 1} and limit {omitted_end - omitted_start + 1} for these lines."
    )
    capped = _join_capped(head, marker, tail, stub)
    capped_tokens = estimate_tokens(capped)
    saved = raw_tokens - capped_tokens
    if (
        saved < settings.min_saved_tokens
        or len(capped) >= len(content)
        or capped_tokens > settings.tokens
    ):
        return None
    return CapDecision(
        text=capped,
        omitted_start_line=omitted_start,
        omitted_end_line=omitted_end,
        raw_tokens=raw_tokens,
        capped_tokens=capped_tokens,
    )


def apply_read_cap(
    *,
    tool_name: str,
    tool_response: object,
    effective_text: str,
    request: ReadRequest | None,
    settings: CapSettings,
    session_id: str,
    tool_input: object,
    tool_use_id: str | None,
    turn: int,
    shadow: bool,
    store_result,
) -> CapApplication | None:
    """Return a cap decision, or None when the original Read must pass through."""
    if tool_name != "Read" or request is None:
        return None
    if not effective_text or withheld_by_dlp(effective_text):
        return None
    if "\x00" in effective_text:
        return None
    if _HANDLE_MARK in effective_text or _RCLM_MARK in effective_text:
        return None
    if not envelope_accepts(tool_response, effective_text):
        return None
    expected_lines = request.end_line - request.start_line + 1
    if line_count(effective_text) != expected_lines:
        return None
    if estimate_tokens(effective_text) <= settings.tokens:
        return None

    preview_stub = _preview_stub(effective_text, tool_input, tool_use_id)
    preview = build_capped_text(effective_text, request, settings, stub=preview_stub)
    if preview is None:
        return None

    reference: ArtifactReference | None = None
    if not shadow:
        reference = store_result(
            session_id,
            effective_text,
            provider="claude",
            tool_name=tool_name,
            tool_input=tool_input,
            tool_use_id=tool_use_id,
        )
        if reference is None:
            return None
        decision = build_capped_text(effective_text, request, settings, stub=reference.stub)
        if decision is None:
            return None
        handle = reference.handle
    else:
        decision = preview
        handle = _preview_handle(effective_text)

    saved = max(0, decision.raw_tokens - decision.capped_tokens)
    events = (
        mechanism_saving_event(
            MECHANISM,
            applied=not shadow,
            tokens_saved_estimate=saved,
            measurement_kind="measured",
            file_path=request.display_path,
            raw_token_estimate=decision.raw_tokens,
            compressed_token_estimate=decision.capped_tokens,
        ),
        {
            "event_type": "ToolTransformation",
            "tool_use_id": tool_use_id,
            "was_compressed": True,
            "compression_strategy": MECHANISM,
            "raw_token_estimate": decision.raw_tokens,
            "compressed_token_estimate": decision.capped_tokens,
            "tokens_saved_estimate": saved,
            "compression_ratio": decision.capped_tokens / max(1, decision.raw_tokens),
            "measurement_kind": "measured",
            "file_path": request.display_path,
            "applied": not shadow,
            "artifact_handle": handle,
            "omitted_start_line": decision.omitted_start_line,
            "omitted_end_line": decision.omitted_end_line,
        },
    )
    record = {
        "path": request.path,
        "display_path": request.display_path,
        "content_hash": request.metadata.content_hash,
        "omitted_start_line": decision.omitted_start_line,
        "omitted_end_line": decision.omitted_end_line,
        "handle": handle,
        "turn": turn,
        "applied": not shadow,
    }
    return CapApplication(
        replacement=None if shadow else decision.text,
        events=events,
        handle=handle if not shadow else None,
        omitted_start_line=decision.omitted_start_line,
        omitted_end_line=decision.omitted_end_line,
        applied=not shadow,
        record=record,
    )


def remember_cap(state: dict, record: dict) -> dict:
    state = _normalise_state(state)
    caps = [item for item in state["caps"] if isinstance(item, dict)]
    caps.append(record)
    state["caps"] = caps[-MAX_CAP_RECORDS:]
    return state


def detect_follow_ups(
    state: dict,
    *,
    tool_name: str,
    tool_input: object,
    request: ReadRequest | None,
    turn: int,
    tool_use_id: str | None,
) -> tuple[dict, ...]:
    """Emit follow-up events when a later call revisits an applied cap."""
    state = _normalise_state(state)
    events: list[dict] = []
    if tool_name == "Read" and request is not None:
        for record in state["caps"]:
            if not record.get("applied"):
                continue
            if record.get("path") != request.path:
                continue
            if record.get("content_hash") != request.metadata.content_hash:
                continue
            omitted_start = record.get("omitted_start_line")
            omitted_end = record.get("omitted_end_line")
            cap_turn = record.get("turn")
            if not all(isinstance(value, int) for value in (omitted_start, omitted_end, cap_turn)):
                continue
            if request.end_line < omitted_start or request.start_line > omitted_end:
                continue
            events.append(
                _follow_up_event(
                    kind="omitted_range_reread",
                    turns_since_cap=max(0, turn - cap_turn),
                    tool_use_id=tool_use_id,
                    file_path=request.display_path,
                )
            )
    if tool_name == "Bash" and isinstance(tool_input, dict):
        command = tool_input.get("command")
        if isinstance(command, str):
            for record in state["caps"]:
                handle = record.get("handle")
                cap_turn = record.get("turn")
                if (
                    record.get("applied")
                    and isinstance(handle, str)
                    and handle
                    and handle in command
                    and isinstance(cap_turn, int)
                ):
                    events.append(
                        _follow_up_event(
                            kind="handle_recall",
                            turns_since_cap=max(0, turn - cap_turn),
                            tool_use_id=tool_use_id,
                            file_path=record.get("display_path"),
                        )
                    )
    return tuple(events)


def _follow_up_event(
    *,
    kind: str,
    turns_since_cap: int,
    tool_use_id: str | None,
    file_path: object,
) -> dict:
    event = {
        "event_type": "ReadCapFollowUp",
        "kind": kind,
        "turns_since_cap": turns_since_cap,
        "tool_use_id": tool_use_id,
    }
    if isinstance(file_path, str) and file_path:
        event["file_path"] = file_path
    return event


def _take_lines(
    lines: list[str],
    budget_tokens: int,
    *,
    from_start: bool,
    reserved_tail: int = 0,
    reserved_head: int = 0,
) -> list[str]:
    if from_start:
        available = lines[: max(0, len(lines) - reserved_tail)]
        chosen = [available[0]] if available else []
        for line in available[1:]:
            candidate = chosen + [line]
            if estimate_tokens("".join(candidate)) > budget_tokens:
                break
            chosen = candidate
        return chosen

    available = lines[reserved_head:]
    chosen = [available[-1]] if available else []
    for line in reversed(available[:-1]):
        candidate = [line] + chosen
        if estimate_tokens("".join(candidate)) > budget_tokens:
            break
        chosen = candidate
    return chosen


def _join_capped(head: list[str], marker: str, tail: list[str], stub: str) -> str:
    parts: list[str] = []
    parts.extend(head)
    if head and not head[-1].endswith("\n"):
        parts.append("\n")
    parts.append(marker + "\n")
    parts.extend(tail)
    if tail and not tail[-1].endswith("\n"):
        parts.append("\n")
    parts.append(stub if stub.endswith("\n") else stub + "\n")
    return "".join(parts)


def _preview_handle(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{HANDLE_PREFIX}{digest}"


def _preview_stub(text: str, tool_input: object, tool_use_id: str | None) -> str:
    from rclm.hooks.tool_semantics import semantic_target

    provenance = ArtifactProvenance(
        provider="claude",
        tool_name="Read",
        tool_use_id=tool_use_id,
        target=semantic_target("Read", tool_input),
    ).bounded()
    return build_stub(_preview_handle(text), len(text), provenance)


def _normalise_state(state: dict | None) -> dict:
    if not isinstance(state, dict) or state.get("version") != STATE_VERSION:
        return empty_state()
    if not isinstance(state.get("caps"), list):
        state["caps"] = []
    return state
