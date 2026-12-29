"""Core replay loop: reproduce the shipped mechanisms over captured tool calls.

Mirrors the real hook precedence (see e.g. claude_handler.py's PostToolUse):
range-cache hits win, while cache misses fall through so execution compaction
and hash dedupe can still inspect the unchanged result:

    range_cache (H1)  ->  exec_compaction (shell compaction)  ->  hash_dedupe

Every mechanism function used here is imported from the shipped modules —
never reimplemented — per docs/work_context/PRD_Replay_MCP.md §8.

Denominator ("text tool-result tokens", PRD §8 step 5) is broader than what
the mechanisms can reach: it is every non-image tool result's text, whether
or not any mechanism could touch it (Report 1's total spans all captured
tool calls, not just shell-tool ones). Where the shipped
`extract_text_envelope` finds one unambiguous text field, that field is what
gets tokenized and is also what the mechanisms operate on. Where it can't
(structured results with no single text field, or explicit error results),
replay falls back to a full serialization of the captured result — still
counted, but never mechanism-eligible.

Claude Code's structured Edit/Write results are the exception: the capture
holds bookkeeping (`originalFile`, `structuredPatch`, the written `content`)
that the model never receives. They are counted as the one-line confirmation
Claude Code actually returns, and are never mechanism-eligible.

`is_reachable` marks whether some selected mechanism actually looked at a
call's tool type at all (regardless of whether it found anything to reduce).
It is set per call by whichever `_try_*` function produced the best record,
not inferred after the fact from the tool name.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Literal

from rclm.hooks import authored_reads, dedupe, image_lifecycle
from rclm.hooks.read_cache import process_read
from rclm.hooks.recallable_artifacts import HANDLE_PREFIX, ArtifactProvenance, build_stub
from rclm.hooks.result_delta import process_delta
from rclm.hooks.tool_result_transform import compact_tool_result, extract_tool_text_envelope
from rclm.hooks.tool_semantics import (
    normalized_tool_name,
    supports_result_compaction,
    tool_family,
)
from rclm.replay.read_request import build_antigravity_view_request, build_read_request
from rclm.replay.tokenizer import count_tokens

Mechanism = Literal[
    "range_cache", "shell_compaction", "stateful_delta", "hash_dedupe", "authored_read"
]
ALL_MECHANISMS: tuple[Mechanism, ...] = (
    "range_cache",
    "shell_compaction",
    "stateful_delta",
    "hash_dedupe",
)
# Opt-in: measured separately so the published combined figure keeps meaning
# "mechanisms that ship in the hooks today".
EXPERIMENTAL_MECHANISMS: tuple[Mechanism, ...] = ("authored_read",)

_READ_ATTEMPT_TOOL_NAMES = frozenset(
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
_IMAGE_SNIFF_CHARS = 4096

Classification = Literal["shaped", "uncovered", "unresolvable", "image"]


@dataclass(frozen=True)
class ToolCallReplay:
    index: int
    tool_name: str
    classification: Classification
    mechanism: str | None
    original_tokens: int
    compressed_tokens: int
    is_reachable: bool


@dataclass
class ReplayResult:
    calls: list[ToolCallReplay] = field(default_factory=list)

    @property
    def text_result_tokens(self) -> int:
        return sum(c.original_tokens for c in self.calls if c.classification != "image")

    @property
    def tokens_removed(self) -> int:
        return sum(
            max(0, c.original_tokens - c.compressed_tokens)
            for c in self.calls
            if c.classification == "shaped"
        )

    @property
    def unresolvable_calls(self) -> list[ToolCallReplay]:
        return [c for c in self.calls if c.classification == "unresolvable"]

    @property
    def image_calls(self) -> list[ToolCallReplay]:
        return [c for c in self.calls if c.classification == "image"]

    @property
    def shaped_calls(self) -> list[ToolCallReplay]:
        return [c for c in self.calls if c.classification == "shaped"]

    def coverage_by_class(self) -> dict[str, int]:
        """Tokens grouped by reach class, matching PRD §9's coverage.by_class.

        `unresolvable` and `image` calls are excluded here: we don't know
        their reduction potential either way, so they're reported separately
        rather than folded into a reach bucket.
        """
        buckets = {"shaped": 0, "uncovered_shell": 0, "uncoverable": 0}
        for call in self.calls:
            if call.classification in ("image", "unresolvable"):
                continue
            if call.classification == "shaped":
                buckets["shaped"] += call.original_tokens
            elif call.is_reachable:
                buckets["uncovered_shell"] += call.original_tokens
            else:
                buckets["uncoverable"] += call.original_tokens
        return buckets

    def pct_of_result_chars_reachable(self) -> float:
        """Share of (non-image, resolvable) text tokens the transform core can
        reach at all — shaped or uncovered_shell — regardless of whether a
        reduction actually happened."""
        by_class = self.coverage_by_class()
        reachable = by_class["shaped"] + by_class["uncovered_shell"]
        total = reachable + by_class["uncoverable"]
        return round(100 * reachable / total, 2) if total else 0.0


def _full_text(tool_response: object) -> str:
    """Broad text representation of a captured result, for the denominator
    only. Mechanisms never operate on this — they use the narrower
    `extract_text_envelope` field, matching what the shipped transforms see."""
    if tool_response is None:
        return ""
    if isinstance(tool_response, str):
        return tool_response
    try:
        return json.dumps(tool_response, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(tool_response)


def _looks_like_encoded_image(sample: str) -> bool:
    return "data:image/" in sample[:_IMAGE_SNIFF_CHARS].lower()


def _is_image(tool_response: object) -> bool:
    """Broader than `image_lifecycle.find_image`: also catches shapes it
    doesn't recognize (e.g. `{"type": "input_image", "image_url": "data:..."}`
    lists), matching Report 1's exclusion of "recognized image payloads" from
    the text denominator regardless of the exact wire shape."""
    if image_lifecycle.find_image(tool_response) is not None:
        return True
    if isinstance(tool_response, str):
        return _looks_like_encoded_image(tool_response)
    if isinstance(tool_response, (dict, list)):
        try:
            sample = json.dumps(tool_response, ensure_ascii=False)
        except (TypeError, ValueError):
            return False
        return _looks_like_encoded_image(sample)
    return False


# Claude's plain Write/MultiEdit are not in the shared "edit" family (which is
# deliberately limited to tools with a compaction adapter), but they mutate
# files all the same.
_EXTRA_EDIT_NAMES = frozenset({"write", "multiedit", "notebookedit"})


def _is_edit_call(tool_name: str) -> bool:
    return tool_family(tool_name) == "edit" or normalized_tool_name(tool_name) in _EXTRA_EDIT_NAMES


def _claude_edit_confirmation(tool_name: str, tool_response: object) -> str | None:
    """Model-visible text for a structured Claude Code Edit/Write result."""
    if not _is_edit_call(tool_name) or not isinstance(tool_response, dict):
        return None
    path = tool_response.get("filePath")
    if not isinstance(path, str) or not (
        "originalFile" in tool_response or "structuredPatch" in tool_response
    ):
        return None
    if tool_response.get("type") == "create":
        return f"File created successfully at: {path}"
    return f"The file {path} has been updated successfully."


def _split_read(
    tool_name: str,
    tool_input: dict,
    original_text: str,
    built: tuple,
) -> tuple | None:
    """Return (request, numbered/plain block, header prefix, trailing remainder)."""
    request, trailing = built
    prefix = ""
    antigravity = (
        build_antigravity_view_request(tool_input, original_text)
        if tool_name.lower() in {"view_file", "read_file"}
        else None
    )
    if tool_name.lower() == "view_file" and antigravity is None:
        return None
    if antigravity is not None:
        return antigravity
    block = original_text[: len(original_text) - len(trailing)] if trailing else original_text
    return request, block, prefix, trailing


def authored_recall_stub(
    original_text: str, tool_name: str, path: str, tool_use_id: str | None = None
) -> str:
    """The recall stub production appends after persisting the exact read result."""
    digest = hashlib.sha256(original_text.encode("utf-8", errors="surrogateescape")).hexdigest()
    return build_stub(
        f"{HANDLE_PREFIX}{digest}",
        len(original_text),
        ArtifactProvenance("unknown", tool_name, tool_use_id, path).bounded(),
    )


def _try_authored_read(
    index: int,
    tool_name: str,
    tool_input: object,
    original_text: str,
    authored_state: dict,
    turn: int,
    captured_metadata: object = None,
    tool_use_id: str | None = None,
) -> tuple[ToolCallReplay | None, dict]:
    if tool_name.lower() not in _READ_ATTEMPT_TOOL_NAMES or not isinstance(tool_input, dict):
        return None, authored_state
    built = build_read_request(tool_name, tool_input, original_text, captured_metadata)
    parts = _split_read(tool_name, tool_input, original_text, built) if built else None
    if parts is None:
        return None, authored_state
    request, block, prefix, trailing = parts
    first = block.split("\n", 1)[0]
    numbered = re.match(rf"^\s*{request.start_line}(?:→|\t|: ?)", first) is not None
    decision = authored_reads.elide_authored_runs(
        authored_state, request.path, block, numbered=numbered, turn=turn
    )
    if decision.replacement is None:
        return None, decision.state
    # Production persists the exact read result and appends a recall handle
    # (context_memory.make_text_recallable), so a compacted-away reference stays
    # recoverable. Count that stub, and keep the elision only if it still saves.
    stub = authored_recall_stub(original_text, tool_name, request.path, tool_use_id)
    compressed_text = prefix + decision.replacement.rstrip("\n") + "\n" + stub + "\n" + trailing
    if len(compressed_text) >= len(original_text):
        return None, decision.state
    return (
        ToolCallReplay(
            index=index,
            tool_name=tool_name,
            classification="shaped",
            mechanism="authored_read",
            original_tokens=count_tokens(original_text),
            compressed_tokens=count_tokens(compressed_text),
            is_reachable=True,
        ),
        decision.state,
    )


def _try_range_cache(
    index: int,
    tool_name: str,
    tool_input: object,
    original_text: str,
    read_state: dict,
    turn: int,
    captured_metadata: object = None,
) -> tuple[ToolCallReplay | None, ToolCallReplay | None, dict]:
    """Return (terminal, fallback, updated_read_state).

    A cache hit is terminal. A cache miss or an unparseable native Read is a
    fallback record: downstream mechanisms still get a chance, but Replay
    retains the most precise classification if none of them changes the text.

    Only called when `extract_text_envelope` already succeeded, so
    `original_text` is always real captured text here.
    """
    if tool_name.lower() not in _READ_ATTEMPT_TOOL_NAMES or not isinstance(tool_input, dict):
        return None, None, read_state
    built = build_read_request(tool_name, tool_input, original_text, captured_metadata)
    if built is None:
        # A Read-shaped call H1 can't confidently parse a range for is
        # unresolvable — we cannot tell whether H1 would have reduced it.
        # A Bash call that isn't a recognizable file read is simply not
        # claimed by H1 and falls through to shell compaction / dedupe.
        if tool_name.lower() in {"read", "read_file", "read_text_file", "view_file"}:
            return (
                None,
                ToolCallReplay(
                    index=index,
                    tool_name=tool_name,
                    classification="unresolvable",
                    mechanism=None,
                    original_tokens=count_tokens(original_text),
                    compressed_tokens=count_tokens(original_text),
                    is_reachable=True,
                ),
                read_state,
            )
        return None, None, read_state

    parts = _split_read(tool_name, tool_input, original_text, built)
    if parts is None:
        return None, None, read_state
    request, block, prefix, trailing = parts
    decision = process_read(request, block, read_state, turn=turn)
    read_state = decision.state
    original_tokens = count_tokens(original_text)
    if decision.cache_hit and decision.replacement is not None:
        compressed_text = prefix + decision.replacement + trailing
        return (
            ToolCallReplay(
                index=index,
                tool_name=tool_name,
                classification="shaped",
                mechanism="range_cache",
                original_tokens=original_tokens,
                compressed_tokens=count_tokens(compressed_text),
                is_reachable=True,
            ),
            None,
            read_state,
        )
    return (
        None,
        ToolCallReplay(
            index=index,
            tool_name=tool_name,
            classification="uncovered",
            mechanism=None,
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            is_reachable=True,
        ),
        read_state,
    )


def _try_tool_compaction(
    index: int,
    tool_name: str,
    tool_input: object,
    tool_response: object,
    original_text: str,
) -> ToolCallReplay | None:
    if not supports_result_compaction(tool_name):
        return None
    decision = compact_tool_result(tool_name, tool_input, tool_response)
    original_tokens = count_tokens(original_text)
    if decision is not None:
        return ToolCallReplay(
            index=index,
            tool_name=tool_name,
            classification="shaped",
            mechanism=decision.mechanism,
            original_tokens=original_tokens,
            compressed_tokens=count_tokens(decision.compressed_text),
            is_reachable=True,
        )
    return ToolCallReplay(
        index=index,
        tool_name=tool_name,
        classification="uncovered",
        mechanism=None,
        original_tokens=original_tokens,
        compressed_tokens=original_tokens,
        is_reachable=True,
    )


def _try_stateful_delta(
    index: int,
    tool_name: str,
    tool_input: object,
    original_text: str,
    delta_state: dict,
) -> tuple[ToolCallReplay | None, dict]:
    decision = process_delta(tool_name, tool_input, original_text, delta_state)
    original_tokens = count_tokens(original_text)
    if decision.replacement is None:
        return None, decision.state
    return (
        ToolCallReplay(
            index=index,
            tool_name=tool_name,
            classification="shaped",
            mechanism="stateful_delta",
            original_tokens=original_tokens,
            compressed_tokens=count_tokens(decision.replacement),
            is_reachable=True,
        ),
        decision.state,
    )


def _try_dedupe(
    index: int,
    tool_name: str,
    original_text: str,
    dedupe_state: dict,
    turn: int,
) -> tuple[ToolCallReplay, dict]:
    replacement, dedupe_state, match = dedupe.maybe_dedupe(
        original_text,
        dedupe_state,
        tool_name=tool_name,
        turn=turn,
    )
    original_tokens = count_tokens(original_text)
    if replacement and match:
        return (
            ToolCallReplay(
                index=index,
                tool_name=tool_name,
                classification="shaped",
                mechanism="hash_dedupe",
                original_tokens=original_tokens,
                compressed_tokens=count_tokens(replacement),
                is_reachable=True,
            ),
            dedupe_state,
        )
    return (
        ToolCallReplay(
            index=index,
            tool_name=tool_name,
            classification="uncovered",
            mechanism=None,
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            is_reachable=True,
        ),
        dedupe_state,
    )


def _uncovered_from_full_text(index: int, tool_name: str, tool_response: object) -> ToolCallReplay:
    tokens = count_tokens(_full_text(tool_response))
    return ToolCallReplay(
        index=index,
        tool_name=tool_name,
        classification="uncovered",
        mechanism=None,
        original_tokens=tokens,
        compressed_tokens=tokens,
        is_reachable=False,
    )


def replay_blob(blob: dict, mechanisms: tuple[Mechanism, ...] = ALL_MECHANISMS) -> ReplayResult:
    """Replay one session blob's tool_calls, in captured order.

    Deterministic and offline: no disk, no network, no wall-clock in the
    accounting. `mechanisms` controls which of range_cache / shell_compaction /
    stateful_delta / hash_dedupe are attempted — pass ("shell_compaction",) alone to
    reproduce Report 1, whose replay only covered that mechanism.
    """
    result = ReplayResult()
    read_state: dict = {}
    delta_state: dict = {}
    dedupe_state: dict = {}
    authored_state: dict = {}

    for index, tool_call in enumerate(blob.get("tool_calls") or []):
        tool_name = tool_call.get("tool_name") or ""
        tool_input = tool_call.get("tool_input")
        if _is_edit_call(tool_name) and (written := authored_reads.authored_text(tool_input)):
            authored_state = authored_reads.record_authored(
                authored_state, written[0], written[1], turn=index + 1
            )
        tool_response = tool_call.get("tool_result")
        extra_fields = tool_call.get("extra_fields")
        captured_read_request = (
            extra_fields.get("replay_read_request") if isinstance(extra_fields, dict) else None
        )
        turn = index + 1  # monotonic proxy for turn order; see module docstring

        if _is_image(tool_response):
            result.calls.append(
                ToolCallReplay(
                    index=index,
                    tool_name=tool_name,
                    classification="image",
                    mechanism=None,
                    original_tokens=0,
                    compressed_tokens=0,
                    is_reachable=False,
                )
            )
            continue

        confirmation = _claude_edit_confirmation(tool_name, tool_response)
        if confirmation is not None:
            # The live hook still registers Write's `content` for dedupe, so a
            # later identical result is a real hit; this call itself saves nothing.
            envelope = extract_tool_text_envelope(tool_name, tool_response)
            if envelope is not None and "hash_dedupe" in mechanisms:
                _, dedupe_state, _ = dedupe.maybe_dedupe(
                    envelope.text, dedupe_state, tool_name=tool_name, turn=turn
                )
            result.calls.append(_uncovered_from_full_text(index, tool_name, confirmation))
            continue

        envelope = extract_tool_text_envelope(tool_name, tool_response)
        if envelope is None:
            result.calls.append(_uncovered_from_full_text(index, tool_name, tool_response))
            continue
        original_text = envelope.text

        record: ToolCallReplay | None = None
        fallback: ToolCallReplay | None = None
        if "range_cache" in mechanisms:
            record, fallback, read_state = _try_range_cache(
                index,
                tool_name,
                tool_input,
                original_text,
                read_state,
                turn,
                captured_read_request,
            )

        if record is None and "authored_read" in mechanisms:
            authored_record, authored_state = _try_authored_read(
                index,
                tool_name,
                tool_input,
                original_text,
                authored_state,
                turn,
                captured_read_request,
            )
            if authored_record is not None:
                record = authored_record

        if record is None and "stateful_delta" in mechanisms:
            delta_record, delta_state = _try_stateful_delta(
                index, tool_name, tool_input, original_text, delta_state
            )
            if delta_record is not None:
                record = delta_record

        if record is None and "shell_compaction" in mechanisms:
            shell_record = _try_tool_compaction(
                index, tool_name, tool_input, tool_response, original_text
            )
            if shell_record is not None:
                if shell_record.classification == "shaped":
                    record = shell_record
                elif fallback is None:
                    fallback = shell_record

        if record is None and "hash_dedupe" in mechanisms:
            dedupe_record, dedupe_state = _try_dedupe(
                index, tool_name, original_text, dedupe_state, turn
            )
            if dedupe_record.classification == "shaped":
                record = dedupe_record
            elif fallback is None:
                fallback = dedupe_record

        if record is None:
            if fallback is not None:
                record = fallback
            else:
                tokens = count_tokens(original_text)
                record = ToolCallReplay(
                    index=index,
                    tool_name=tool_name,
                    classification="uncovered",
                    mechanism=None,
                    original_tokens=tokens,
                    compressed_tokens=tokens,
                    is_reachable=False,
                )
        result.calls.append(record)

    return result


__all__ = [
    "ALL_MECHANISMS",
    "EXPERIMENTAL_MECHANISMS",
    "Mechanism",
    "ReplayResult",
    "ToolCallReplay",
    "replay_blob",
]
