"""Entry point for Claude Code hooks: rclm-claude-hooks <EventName>.

Claude Code calls this binary for every lifecycle event, passing JSON on stdin.
All handlers are wrapped in try/except — hook failures must never disrupt Claude Code.
This process always exits 0.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import hashlib
import json
import logging
import os
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rclm import _config
from rclm._models import FileDiff, HookSessionRecord, ToolCall
from rclm._uploader import UploadOutcome, close_session, upload_single
from rclm.hooks import (
    bootstrap,
    brevity,
    brief_cache,
    brief_rank,
    context_memory,
    cross_session_outline,
    dedupe,
    dlp,
    egress_guard,
    hook_health,
    image_eviction,
    image_lifecycle,
    read_cache,
    read_result_cap,
    result_delta,
    session_store,
    start_brief,
    tool_result_transform,
    transcript,  # noqa: E402
)
from rclm.hooks._analytics import (
    aggregate_mechanism_savings,
    compute_session_analytics,
    estimate_tokens,
    mechanism_saving_event,
    merge_mechanism_savings,
)
from rclm.hooks.capture_metadata import child_session_id, native_metadata
from rclm.hooks.compress import maybe_compress
from rclm.hooks.grok_support import (
    grok_session_exists,
    grok_session_model,
    grok_session_title,
    grok_tool_alias,
    is_grok_hook_payload,
    normalize_grok_tool_input,
    rewrite_grok_dlp_delta,
)
from rclm.hooks.handoff_advisor import thresholds_from_config
from rclm.hooks.loop_breaker import analyze as analyze_loop
from rclm.hooks.updater import schedule_session_end_update

logger = logging.getLogger(__name__)

THRESHOLD_ZERO_DURATION = (
    5.0  # seconds; if session duration is below this, treat as zero and omit timestamps
)

CONTEXT_PACK_TIMEOUT_S = 3.0  # SessionStart blocks Claude Code's startup; keep this tight.

# Handoff-advisor thresholds use transcript-estimated tokens. This undercounts
# real billed tokens, but is a fine relative growth signal within one session.
HANDOFF_ADVISOR_MARKER = "handoff_advisor_shown"

CLAUDE_CAPTURE_CAPABILITIES = {
    "native_lifecycle_hooks": True,
    "transcript_primary": True,
    "hook_event_fallback": True,
    "messages": True,
    "tool_calls": True,
    "file_changes": True,
    "provider_usage": True,
    "model_facing_transformations": True,
    "historical_sync": True,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_cwd(session_id: str, payload: dict) -> str:
    """Return the CWD for this session: payload first, then SessionStart event, then ''."""
    cwd = payload.get("cwd", "")
    if cwd:
        return cwd
    for ev in session_store.read_events(session_id):
        if ev.get("event_type") == "SessionStart":
            return ev.get("cwd", "")
    return ""


def _handle_session_start(session_id: str, payload: dict) -> None:
    # Optimization cleanup must never block Claude Code startup.
    with contextlib.suppress(OSError):
        session_store.prune_stale_sidecars()

    session_store.clear_session_finalized(session_id)
    session_store.append_event(
        session_id,
        {
            "event_type": "SessionStart",
            "cwd": payload.get("cwd", ""),
            "timestamp": payload.get("timestamp", _now()),
            "model": _payload_model(session_id, payload),
        },
    )

    cwd = payload.get("cwd", "")
    cfg = _config.load()
    context_blocks: list[str] = []
    try:
        bootstrap_data = asyncio.run(
            asyncio.wait_for(
                bootstrap.fetch(
                    cwd,
                    include_context=bool(cfg.get("context_pack", False) and cwd),
                ),
                CONTEXT_PACK_TIMEOUT_S,
            )
        )
    except Exception:
        bootstrap_data = {}
    session_store.append_event(
        session_id,
        {"event_type": "HookPolicySnapshot", "policy": bootstrap.policy_snapshot("claude")},
    )
    if cfg.get("context_pack", False):
        context = bootstrap.context_text(bootstrap_data)
        if context:
            context_blocks.append(context)
    nudge = bootstrap.signal_nudge_text(bootstrap_data, cfg)
    if nudge:
        context_blocks.append(nudge)
    update_notice = bootstrap.update_notice_text()
    if update_notice:
        context_blocks.append(update_notice)

    try:
        brevity_result = brevity.build_session_start_context(cwd, cfg)
    except Exception:
        brevity_result = None  # Never let brevity detection disrupt Claude Code startup.
    if brevity_result:
        context_blocks.append(brevity_result["text"])
        session_store.append_event(
            session_id,
            {
                "event_type": "BrevityInjected",
                "instruction_hash": brevity_result["instruction_hash"],
                "instruction_tokens": brevity_result["instruction_tokens"],
            },
        )

    try:
        start_brief_result = start_brief.build_session_start_context(cwd, cfg)
    except Exception:
        start_brief_result = None  # Never let the layout card disrupt Claude Code startup.
    if start_brief_result:
        context_blocks.append(start_brief_result["text"])
        session_store.append_event(
            session_id,
            {
                "event_type": "StartBriefInjected",
                "card_hash": start_brief_result["card_hash"],
                "card_tokens": start_brief_result["card_tokens"],
            },
        )

    if cfg.get("start_brief", False):
        with contextlib.suppress(Exception):
            brief_cache.schedule_sync(cwd)

    if context_blocks:
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "SessionStart",
                        "additionalContext": "\n\n".join(context_blocks),
                    },
                    **({"systemMessage": update_notice} if update_notice else {}),
                }
            )
        )


def _handle_pre_tool_use(session_id: str, payload: dict) -> None:
    tool_name = payload.get("tool_name", "")
    tool_input = payload.get("tool_input", {})
    dlp_tool_name = tool_name
    dlp_tool_input = tool_input
    if is_grok_hook_payload(payload):
        dlp_tool_name = grok_tool_alias(str(tool_name))
        dlp_tool_input = normalize_grok_tool_input(str(tool_name), tool_input)
    cfg = _config.load()
    captured_tool_input = tool_input
    if _config.dlp_enabled(cfg):
        captured_tool_input = dlp.redact_high_confidence_value(tool_input) or tool_input

    # Captured before this call is recorded, so loop-breaker sees only prior history.
    prior_events = session_store.read_events(session_id)

    session_store.append_event(
        session_id,
        {
            "event_type": "PreToolUse",
            "tool_name": tool_name,
            "tool_input": captured_tool_input,
            "tool_use_id": payload.get("tool_use_id"),
            "timestamp": payload.get("timestamp", _now()),
        },
    )

    policy = _config.effective_hook_policy(cfg, provider="claude")
    # Loop-breaker is not a compression mechanism; org compression policy
    # must not silently change its legacy shadow behavior.
    shadow = bool(cfg.get("shadow_mode", False))
    # Accumulate delta updates from DLP and compress.  DLP runs first (security
    # takes priority over optimisation, and is never shadow-suppressed); compress
    # sees the DLP-adjusted input.
    effective_input = dict(tool_input)
    changed = False
    hook_output: dict = {"hookEventName": "PreToolUse"}
    cwd = _resolve_cwd(session_id, payload)

    if isinstance(tool_input, dict):
        verdict = egress_guard.check_tool_egress(dlp_tool_name, dlp_tool_input, cfg=cfg)
        if verdict.allowed == 0:
            hook_output.update(
                {
                    "permissionDecision": "deny",
                    "permissionDecisionReason": verdict.reason
                    or "ReclaimLLM Egress Policy blocked this external network request.",
                }
            )
            print(json.dumps({"hookSpecificOutput": hook_output}))
            return

    if _config.dlp_enabled(cfg):
        try:

            def _track(path: str) -> None:
                session_store.append_event(session_id, {"event_type": "DLPTempFile", "path": path})

            dlp_delta = dlp.maybe_redact_input(
                dlp_tool_name,
                dlp_tool_input if isinstance(dlp_tool_input, dict) else effective_input,
                cwd,
                track_temp=_track,
            )
            if dlp_delta:
                if is_grok_hook_payload(payload):
                    dlp_delta = rewrite_grok_dlp_delta(tool_input, dlp_delta)
                effective_input.update(dlp_delta)
                changed = True
        except dlp.DLPRedactionError as exc:
            hook_output.update(
                {
                    "permissionDecision": "deny",
                    "permissionDecisionReason": f"ReclaimLLM DLP blocked this env-file read: {exc}",
                }
            )
            print(json.dumps({"hookSpecificOutput": hook_output}))
            return
        except Exception:
            logger.exception("DLP input inspection failed; passing through unrelated tool input")

    state_id = _context_state_id(session_id, payload)
    try:
        _reset_context_state_after_compaction(state_id, payload)
    except Exception:
        logger.exception("compaction check failed; continuing with existing cache state")

    read_offset: int | None = None
    if policy.enabled("range_cache"):
        try:
            read_state = session_store.read_read_cache_state(state_id)
            if tool_name in {"Write", "Edit", "NotebookEdit"}:
                read_state = read_cache.invalidate_tool_path(
                    read_state, tool_name, effective_input, cwd=cwd
                )
                session_store.write_read_cache_state(state_id, read_state)
            elif tool_name == "Read" and not policy.shadow_for("range_cache"):
                read_offset, read_state = read_cache.next_unseen_offset(
                    effective_input, read_state, cwd=cwd
                )
                session_store.write_read_cache_state(state_id, read_state)
            elif tool_name == "Bash":
                command = effective_input.get("command", "")
                shell = effective_input.get("shell") or ("posix" if os.name == "posix" else os.name)
                request = (
                    read_cache.parse_shell_read(command, cwd=cwd, shell=shell)
                    if isinstance(command, str)
                    else None
                )
                # rclm-read-cache executes argv directly. Keep the one supported
                # read pipeline on PostToolUse measurement-only until the wrapper
                # grows an equally explicit pipeline executor.
                if (
                    request is not None
                    and "|" not in command
                    and not command.lstrip().startswith("rclm-read-cache ")
                ):
                    state_env = (
                        f"RCLM_READ_CACHE_STATE_ID={shlex.quote(state_id)} "
                        if state_id != session_id
                        else ""
                    )
                    effective_input["command"] = (
                        f"CLAUDE_SESSION_ID={shlex.quote(session_id)} {state_env}"
                        f"rclm-read-cache {command}"
                    )
                    changed = True
                    hook_output.update(
                        {
                            "permissionDecision": "allow",
                            "permissionDecisionReason": (
                                "ReclaimLLM validated this as an exact local file read and "
                                "routed it through the session cache."
                            ),
                        }
                    )
                    session_store.append_event(
                        session_id,
                        {
                            "event_type": "ReadCacheWrapped",
                            "tool_use_id": payload.get("tool_use_id"),
                            "replay_read_request": read_cache.serialize_read_request(request),
                        },
                    )
        except Exception:
            pass  # Never let read-cache state handling disrupt Claude Code

    if policy.enabled("exec_compaction"):
        try:
            # Bash rewrites always apply — they route through rclm-compress, which
            # measures and makes its own shadow/enforce output decision. Native
            # Read/Grep shaping is suppressed in shadow mode (see maybe_compress).
            compress_delta = maybe_compress(
                tool_name,
                effective_input,
                shadow=policy.shadow_for("exec_compaction"),
                read_offset=read_offset,
                session_id=session_id,
            )
            if compress_delta:
                effective_input.update(compress_delta)
                changed = True
        except Exception:
            pass  # Never let compression disrupt Claude Code

    if cfg.get("loop_breaker", False):
        try:
            loop_delta = analyze_loop(tool_name, tool_input, prior_events)
            if loop_delta:
                session_store.append_event(
                    session_id,
                    mechanism_saving_event(
                        "H4_loop_breaker",
                        applied=not shadow,
                        tokens_saved_estimate=estimate_tokens(tool_input),
                    ),
                )
                if not shadow:
                    hook_output.update(loop_delta)
        except Exception:
            pass  # Never let loop detection disrupt Claude Code

    if changed:
        hook_output["updatedInput"] = effective_input

    if len(hook_output) > 1:
        print(json.dumps({"hookSpecificOutput": hook_output}))


def _response_text(tool_response: object) -> str:
    """Extract the textual payload Claude exposed for a completed tool call."""
    if isinstance(tool_response, str):
        return tool_response
    if isinstance(tool_response, dict):
        stdout = tool_response.get("stdout")
        stderr = tool_response.get("stderr")
        if isinstance(stdout, str) or isinstance(stderr, str):
            return (stdout if isinstance(stdout, str) else "") + (
                stderr if isinstance(stderr, str) else ""
            )

        content = tool_response.get("content")
        if isinstance(content, str):
            return content

        file_result = tool_response.get("file")
        if isinstance(file_result, dict) and isinstance(file_result.get("content"), str):
            return file_result["content"]

    return str(tool_response or "")


def _claude_tool_output(replacement: object, tool_response: object) -> object:
    """Shape a text replacement the way Claude Code accepts it.

    Claude Code silently ignores a plain-string updatedToolOutput for structured
    results such as Read (`file.content`) and Bash (`stdout`/`stderr`); it only
    honours an object with the original response shape (verified E2E on 2.1.311).
    """
    if not isinstance(replacement, str) or not isinstance(tool_response, dict):
        return replacement
    shaped = dict(tool_response)
    file_result = shaped.get("file")
    if isinstance(file_result, dict) and isinstance(file_result.get("content"), str):
        shaped["file"] = {**file_result, "content": replacement}
        return shaped
    if isinstance(shaped.get("stdout"), str) or isinstance(shaped.get("stderr"), str):
        # _response_text() joins stdout+stderr, so the replacement covers both.
        shaped["stdout"] = replacement
        shaped["stderr"] = ""
        return shaped
    if isinstance(shaped.get("content"), str):
        shaped["content"] = replacement
        return shaped
    return replacement


def _context_state_id(session_id: str, payload: dict) -> str:
    """Key state whose replacements refer back to results already in context.

    A subagent has its own context window, so a stub such as "Lines 1-80
    unchanged since turn 3" is only valid against results that agent saw.
    """
    agent_id = payload.get("agent_id")
    if not isinstance(agent_id, str) or not agent_id:
        return session_id
    safe_agent_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in agent_id)
    return f"{session_id}.agent-{safe_agent_id[:64]}"


def _is_compact_boundary(line: bytes) -> bool:
    try:
        entry = json.loads(line)
    except ValueError:
        return False
    return (
        isinstance(entry, dict)
        and entry.get("type") == "system"
        and entry.get("subtype") == "compact_boundary"
    )


def _reset_context_state_after_compaction(state_id: str, payload: dict) -> None:
    """Drop context-reference state once Claude compacts the transcript.

    Compaction summarises earlier tool results away, so cache stubs and deltas
    pointing at them would leave the model without the content. Only transcript
    bytes appended since the previous check are scanned.
    """
    transcript_path = payload.get("agent_transcript_path") or payload.get("transcript_path")
    if not isinstance(transcript_path, str) or not transcript_path:
        return
    offset = session_store.read_transcript_cursor(state_id)
    try:
        with open(Path(transcript_path).expanduser(), "rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            if offset > size:  # transcript replaced; rescan from the start
                offset = 0
            handle.seek(offset)
            chunk = handle.read(size - offset)
    except OSError:
        return
    complete = chunk.rfind(b"\n") + 1
    if complete == 0:
        return
    compacted = any(
        _is_compact_boundary(line)
        for line in chunk[:complete].splitlines()
        if b"compact_boundary" in line
    )
    session_store.write_transcript_cursor(state_id, offset + complete)
    if compacted:
        session_store.reset_context_reference_state(state_id)


def _handle_post_tool_use(session_id: str, payload: dict) -> None:
    from rclm.hooks.git_capture import capture_tool

    tool_name = payload.get("tool_name", "")
    tool_input = payload.get("tool_input", {})
    tool_response = payload.get("tool_response")
    dlp_tool_name = tool_name
    dlp_tool_input = tool_input
    if is_grok_hook_payload(payload):
        dlp_tool_name = grok_tool_alias(str(tool_name))
        dlp_tool_input = normalize_grok_tool_input(str(tool_name), tool_input)

    # Captured before this call is recorded, so read-cache compares against
    # prior reads only.
    prior_events = session_store.read_events(session_id)

    cfg = _config.load()
    policy = _config.effective_hook_policy(cfg, provider="claude")
    cwd = _resolve_cwd(session_id, payload)
    state_id = _context_state_id(session_id, payload)
    agent = payload.get("agent_id")
    evidence_session = (
        child_session_id(session_id, agent) if isinstance(agent, str) and agent else session_id
    )
    capture_tool(evidence_session, cwd, tool_name, tool_input, tool_response)
    try:
        _reset_context_state_after_compaction(state_id, payload)
    except Exception:
        logger.exception("compaction check failed; continuing with existing cache state")
    dlp_replacement: object | None = None
    captured_response = tool_response
    is_image_result = (
        policy.enabled("image_downscale") and image_lifecycle.find_image(tool_response) is not None
    )
    if _config.dlp_enabled(cfg) and not is_image_result:
        try:
            redact_all = dlp.input_may_read_env(
                dlp_tool_name,
                dlp_tool_input if isinstance(dlp_tool_input, dict) else {},
            )
            if isinstance(tool_response, str):
                dlp_replacement = dlp.maybe_redact_output(
                    dlp_tool_name, tool_response, cwd, redact_all=redact_all
                )
                if dlp_replacement is not None:
                    captured_response = dlp_replacement
            else:
                redacted_value = dlp.maybe_redact_value(tool_response, cwd, redact_all=redact_all)
                if redacted_value is not None:
                    captured_response = redacted_value
                    # Keep the structured shape: Claude ignores a string replacement here.
                    dlp_replacement = redacted_value
        except dlp.DLPRedactionError as exc:
            if dlp.input_may_read_env(
                dlp_tool_name,
                dlp_tool_input if isinstance(dlp_tool_input, dict) else {},
            ):
                dlp_replacement = f"[rclm DLP] Output withheld: {exc}"
                captured_response = dlp_replacement
            else:
                logger.warning("DLP could not inspect %s output: %s", tool_name, exc)

    tool_use_id = payload.get("tool_use_id")
    wrapped_event = next(
        (
            event
            for event in reversed(prior_events)
            if event.get("event_type") == "ReadCacheWrapped"
            and event.get("tool_use_id") == tool_use_id
        ),
        None,
    )
    range_claimed = wrapped_event is not None
    request = (
        read_cache.deserialize_read_request(wrapped_event.get("replay_read_request"))
        if wrapped_event is not None
        else None
    )
    needs_read_request = policy.enabled("range_cache") or (
        tool_name == "Read"
        and (policy.enabled("cross_session_outline") or policy.enabled("read_result_cap"))
    )
    if needs_read_request and request is None and tool_name in {"Read", "Bash"}:
        if tool_name == "Read":
            request = read_cache.native_read_request(tool_input, cwd=cwd)
        elif not range_claimed:
            command = tool_input.get("command", "")
            shell = tool_input.get("shell") or ("posix" if os.name == "posix" else os.name)
            if isinstance(command, str):
                request = read_cache.parse_shell_read(command, cwd=cwd, shell=shell)

    captured_post_input = tool_input
    if _config.dlp_enabled(cfg):
        captured_post_input = dlp.redact_high_confidence_value(tool_input) or tool_input
    post_event = {
        "event_type": "PostToolUse",
        "tool_name": tool_name,
        "tool_input": captured_post_input,
        "tool_response": captured_response,
        "dlp_redacted": dlp_replacement is not None,
        "tool_use_id": tool_use_id,
        "timestamp": payload.get("timestamp", _now()),
    }
    if request is not None:
        post_event["replay_read_request"] = read_cache.serialize_read_request(request)

    session_store.append_event(session_id, post_event)

    shadow = policy.legacy_shadow
    hook_output: dict = {"hookEventName": "PostToolUse"}
    context_notes: list[str] = []

    # Image-shaped results (Read of an image file, screenshot-tool MCP results)
    # have no meaningful text form — DLP/read-cache/dedupe below all operate on
    # `_response_text()`, which would otherwise stringify the raw base64
    # payload for no benefit. Handle them separately and return early.
    if is_image_result:
        shadow = policy.shadow_for("image_downscale")
        try:
            image_result = image_lifecycle.maybe_downscale_image_result(
                tool_response,
                max_dim=int(cfg.get("image_max_dim", image_lifecycle.DEFAULT_MAX_DIM)),
            )
        except Exception:
            logger.exception("image downscale failed; passing through tool result")
            image_result = None

        if image_result is not None:
            session_store.append_event(
                session_id,
                mechanism_saving_event(
                    image_lifecycle.MECHANISM,
                    applied=not shadow,
                    tokens_saved_estimate=image_result.tokens_saved_estimate,
                    measurement_kind="measured",
                    raw_token_estimate=image_result.raw_token_estimate,
                    compressed_token_estimate=image_result.compressed_token_estimate,
                ),
            )
            session_store.append_event(
                session_id,
                {
                    "event_type": "ToolTransformation",
                    "tool_use_id": payload.get("tool_use_id"),
                    "was_compressed": True,
                    "compression_strategy": image_lifecycle.MECHANISM,
                    "raw_token_estimate": image_result.raw_token_estimate,
                    "compressed_token_estimate": image_result.compressed_token_estimate,
                    "tokens_saved_estimate": image_result.tokens_saved_estimate,
                    "compression_ratio": image_result.compression_ratio,
                    "measurement_kind": "measured",
                    "applied": not shadow,
                },
            )
            if not shadow:
                hook_output["updatedToolOutput"] = image_result.new_tool_response

        try:
            eviction_state = session_store.read_image_eviction_state(session_id)
            turn = sum(1 for event in prior_events if event.get("event_type") == "PostToolUse") + 1
            eviction_measurement, eviction_state = image_eviction.maybe_track_eviction(
                tool_response,
                eviction_state,
                tool_name=tool_name,
                tool_input=tool_input,
                turn=turn,
            )
            session_store.write_image_eviction_state(session_id, eviction_state)
            if eviction_measurement is not None:
                session_store.append_event(
                    session_id,
                    mechanism_saving_event(
                        image_eviction.MECHANISM,
                        # Task 2 never applies, unconditionally — not gated by
                        # shadow_mode. It has no rewrite path at all in this
                        # change; enforcement ships separately once the modeled
                        # cost formula is validated against real cache telemetry.
                        applied=False,
                        tokens_saved_estimate=eviction_measurement["net_tokens"],
                        measurement_kind="estimated",
                        raw_token_estimate=eviction_measurement["would_save_tokens"],
                        modeled_cost_estimate=eviction_measurement["modeled_cost_tokens"],
                    ),
                )
        except Exception:
            logger.exception("image eviction tracking failed; no-op")

        if len(hook_output) > 1:
            print(json.dumps({"hookSpecificOutput": hook_output}))
        return

    # DLP runs first so every downstream mechanism (read-cache included) only
    # ever sees secret-free content — never the raw response.
    effective_text = _response_text(captured_response)
    artifact_handle: str | None = None

    if dlp_replacement is not None:
        hook_output["updatedToolOutput"] = dlp_replacement
        context_notes.append("[rclm DLP] Secrets were redacted from the tool response.")

    outline_claimed = False
    if (
        policy.enabled("cross_session_outline")
        and tool_name == "Read"
        and request is not None
        and dlp_replacement is None
    ):
        try:
            outline = cross_session_outline.apply_outline(
                request,
                effective_text,
                session_id=session_id,
                state_id=state_id,
                cwd=cwd,
                shadow=policy.shadow_for("cross_session_outline"),
            )
            for event in outline.events:
                session_store.append_event(session_id, event)
            replacement = outline.replacement
            if replacement is not None and _config.dlp_enabled(cfg):
                replacement = dlp.maybe_redact_output(tool_name, replacement, cwd) or replacement
            if replacement is not None:
                effective_text = replacement
                hook_output["updatedToolOutput"] = replacement
                # The model never saw these lines, so the range cache must not
                # record them as delivered.
                outline_claimed = True
                range_claimed = True
        except Exception:
            logger.exception("cross-session outline failed; passing through tool result")

    if policy.enabled("range_cache") and tool_name in {"Read", "Bash"} and not outline_claimed:
        try:
            if request is not None:
                state = session_store.read_read_cache_state(state_id)
                turn = (
                    sum(1 for event in prior_events if event.get("event_type") == "PostToolUse") + 1
                )
                # Wrapped Bash reads were already served by rclm-read-cache before
                # Claude received the result; only measure them here.
                shadow = wrapped_event is not None or policy.shadow_for("range_cache")
                application = read_cache.apply_range_cache(
                    request,
                    effective_text,
                    state,
                    turn=turn,
                    tool_use_id=tool_use_id,
                    shadow=shadow,
                )
                session_store.write_read_cache_state(state_id, application.state)
                for event in application.events:
                    session_store.append_event(session_id, event)
                if application.replacement is not None and not shadow:
                    effective_text = application.replacement
                    hook_output["updatedToolOutput"] = application.replacement
                # A first-seen range updates H1 state but leaves the result
                # unchanged. Let compaction/dedupe inspect that unchanged text;
                # only a real cache-hit replacement claims precedence.
                range_claimed = range_claimed or bool(application.events)
        except Exception:
            logger.exception("range cache failed; passing through tool result")

    delta_claimed = False
    if policy.enabled("exec_compaction") and not range_claimed:
        shadow = policy.shadow_for("exec_compaction")
        try:
            state = session_store.read_result_delta_state(state_id)
            delta = result_delta.process_delta(tool_name, tool_input, effective_text, state)
            session_store.write_result_delta_state(state_id, delta.state)
            if delta.replacement is not None:
                replacement = delta.replacement
                if not shadow:
                    replacement, artifact_handle = context_memory.make_text_recallable(
                        session_id,
                        effective_text,
                        replacement,
                        provider="claude",
                        tool_name=tool_name,
                        tool_input=tool_input,
                        tool_use_id=tool_use_id,
                    )
                raw_tokens = estimate_tokens(effective_text)
                compressed_tokens = estimate_tokens(replacement)
                session_store.append_event(
                    session_id,
                    mechanism_saving_event(
                        "stateful_delta",
                        applied=not shadow,
                        tokens_saved_estimate=max(0, raw_tokens - compressed_tokens),
                        measurement_kind="measured",
                        raw_token_estimate=raw_tokens,
                        compressed_token_estimate=compressed_tokens,
                    ),
                )
                if not shadow:
                    effective_text = replacement
                    hook_output["updatedToolOutput"] = replacement
                delta_claimed = not shadow
        except Exception:
            logger.exception("stateful result delta failed; passing through tool result")

    if policy.enabled("exec_compaction") and not range_claimed and not delta_claimed:
        shadow = policy.shadow_for("exec_compaction")
        try:
            transform_input = hook_output.get("updatedToolOutput", tool_response)
            decision = tool_result_transform.compact_tool_result(
                tool_name,
                tool_input,
                transform_input,
            )
            if decision is not None:
                if not shadow:
                    decision, artifact_handle = context_memory.make_decision_recallable(
                        session_id,
                        transform_input,
                        decision,
                        provider="claude",
                        tool_name=tool_name,
                        tool_input=tool_input,
                        tool_use_id=tool_use_id,
                    )
                for event in tool_result_transform.analytics_events(
                    decision,
                    tool_use_id=tool_use_id,
                    applied=not shadow,
                ):
                    session_store.append_event(session_id, event)
                if not shadow:
                    effective_text = decision.compressed_text
                    # Claude's PostToolUse contract accepts text/object output,
                    # not a top-level content array. Preserve list envelopes in
                    # capture, but serialize them for the model-visible update.
                    hook_output["updatedToolOutput"] = (
                        decision.model_text
                        if isinstance(decision.wire_replacement, list)
                        else decision.wire_replacement
                    )
        except Exception:
            logger.exception("tool-result compaction failed; passing through tool result")

    compression = _config.compression_config(cfg)
    if policy.enabled("hash_dedupe") and not range_claimed and not delta_claimed:
        shadow = policy.shadow_for("hash_dedupe")
        try:
            state = session_store.read_dedupe_state(state_id)
            turn = sum(1 for event in prior_events if event.get("event_type") == "PostToolUse") + 1
            replacement, state, match = dedupe.maybe_dedupe(
                effective_text,
                state,
                tool_name=tool_name,
                turn=turn,
                cwd=cwd,
                min_chars=int(compression["min_dedupe_chars"]),
            )
            session_store.write_dedupe_state(state_id, state)
            if replacement and match:
                raw_tokens = estimate_tokens(effective_text)
                compressed_tokens = estimate_tokens(replacement)
                saved = max(0, raw_tokens - compressed_tokens)
                session_store.append_event(
                    session_id,
                    mechanism_saving_event(
                        "hash_dedupe",
                        applied=not shadow,
                        tokens_saved_estimate=saved,
                        measurement_kind="measured",
                    ),
                )
                session_store.append_event(
                    session_id,
                    {
                        "event_type": "ToolTransformation",
                        "tool_use_id": payload.get("tool_use_id"),
                        "was_compressed": True,
                        "compression_strategy": "hash_dedupe",
                        "raw_token_estimate": raw_tokens,
                        "compressed_token_estimate": compressed_tokens,
                        "tokens_saved_estimate": saved,
                        "compression_ratio": len(replacement) / max(1, len(effective_text)),
                        "measurement_kind": "measured",
                        "applied": not shadow,
                    },
                )
                if not shadow:
                    effective_text = replacement
                    hook_output["updatedToolOutput"] = replacement
        except Exception:
            logger.exception("hash dedupe failed; passing through tool result")

    if policy.enabled("read_result_cap"):
        try:
            turn = sum(1 for event in prior_events if event.get("event_type") == "PostToolUse") + 1
            cap_state = session_store.read_read_cap_state(state_id)
            for event in read_result_cap.detect_follow_ups(
                cap_state,
                tool_name=tool_name,
                tool_input=tool_input,
                request=request if tool_name == "Read" else None,
                turn=turn,
                tool_use_id=tool_use_id,
            ):
                session_store.append_event(session_id, event)

            prior_changed_output = "updatedToolOutput" in hook_output and (
                hook_output.get("updatedToolOutput") is not dlp_replacement
            )
            if (
                tool_name == "Read"
                and not outline_claimed
                and not range_claimed
                and not delta_claimed
                and not prior_changed_output
            ):
                settings = _config.read_result_cap_settings(cfg)
                application = read_result_cap.apply_read_cap(
                    tool_name=tool_name,
                    tool_response=captured_response,
                    effective_text=effective_text,
                    request=request,
                    settings=read_result_cap.CapSettings(
                        tokens=int(settings["tokens"]),
                        head_ratio=float(settings["head_ratio"]),
                        min_saved_tokens=int(settings["min_saved_tokens"]),
                    ),
                    session_id=session_id,
                    tool_input=tool_input,
                    tool_use_id=tool_use_id,
                    turn=turn,
                    shadow=policy.shadow_for("read_result_cap"),
                    store_result=context_memory.store_result,
                )
                if application is not None:
                    for event in application.events:
                        session_store.append_event(session_id, event)
                    if application.applied and application.record is not None:
                        session_store.write_read_cap_state(
                            state_id,
                            read_result_cap.remember_cap(cap_state, application.record),
                        )
                    if application.applied and application.replacement is not None:
                        effective_text = application.replacement
                        hook_output["updatedToolOutput"] = application.replacement
                        artifact_handle = application.handle
                        if (
                            policy.enabled("range_cache")
                            and request is not None
                            and application.omitted_start_line is not None
                            and application.omitted_end_line is not None
                        ):
                            cache_state = session_store.read_read_cache_state(state_id)
                            cache_state = read_cache.forget_delivered_span(
                                cache_state,
                                request.path,
                                application.omitted_start_line,
                                application.omitted_end_line,
                            )
                            session_store.write_read_cache_state(state_id, cache_state)
        except Exception:
            logger.exception("read result cap failed; passing through tool result")

    try:
        context_memory.observe_tool(
            session_id,
            tool_name,
            tool_input,
            captured_response,
            tool_use_id=tool_use_id,
            artifact_handle=artifact_handle,
            cwd=cwd,
        )
    except Exception:
        logger.exception("task ledger update failed; continuing without ledger state")

    if context_notes:
        hook_output["additionalContext"] = " ".join(context_notes)

    if "updatedToolOutput" in hook_output:
        # Shape from the DLP-scrubbed response so no unreplaced field leaks a secret.
        hook_output["updatedToolOutput"] = _claude_tool_output(
            hook_output["updatedToolOutput"], captured_response
        )

    if len(hook_output) > 1:
        print(json.dumps({"hookSpecificOutput": hook_output}))


def _handle_post_tool_use_failure(session_id: str, payload: dict) -> None:
    """Record a failed tool call so the loop-breaker can see consecutive failures."""
    tool_name = payload.get("tool_name", "")
    tool_input = payload.get("tool_input", {})
    tool_output = payload.get("tool_output")
    dlp_tool_name = tool_name
    dlp_tool_input = tool_input
    if is_grok_hook_payload(payload):
        dlp_tool_name = grok_tool_alias(str(tool_name))
        dlp_tool_input = normalize_grok_tool_input(str(tool_name), tool_input)
    if _config.dlp_enabled():
        try:
            redacted = dlp.maybe_redact_value(
                tool_output,
                _resolve_cwd(session_id, payload),
                redact_all=dlp.input_may_read_env(
                    dlp_tool_name,
                    dlp_tool_input if isinstance(dlp_tool_input, dict) else {},
                ),
            )
            if redacted is not None:
                tool_output = redacted
        except dlp.DLPRedactionError as exc:
            if dlp.input_may_read_env(
                dlp_tool_name,
                dlp_tool_input if isinstance(dlp_tool_input, dict) else {},
            ):
                tool_output = f"[rclm DLP] Output withheld: {exc}"
    session_store.append_event(
        session_id,
        {
            "event_type": "ToolFailure",
            "tool_name": tool_name,
            "tool_use_id": payload.get("tool_use_id"),
            "tool_input": payload.get("tool_input", {}),
            "tool_output": tool_output,
            "timestamp": payload.get("timestamp", _now()),
        },
    )


def _handle_user_prompt_submit(session_id: str, payload: dict) -> None:
    prior_events = session_store.read_events(session_id)
    prompt = payload.get("prompt", "")

    session_store.append_event(
        session_id,
        {
            "event_type": "UserPromptSubmit",
            "prompt": prompt,
            "timestamp": payload.get("timestamp", _now()),
        },
    )

    cfg = _config.load()
    cwd = _resolve_cwd(session_id, payload)
    try:
        rank_result = brief_rank.build_prompt_context(
            cwd, session_id, prompt, cfg, prior_events=prior_events
        )
    except Exception:
        rank_result = None  # Never let a ranking failure or timeout block the prompt.
    if rank_result:
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "UserPromptSubmit",
                        "additionalContext": rank_result["text"],
                    }
                }
            )
        )


def _extract_file_diffs_from_tool_calls(
    tool_calls: list[ToolCall],
    cwd: str = "",
) -> list[FileDiff]:
    """Extract FileDiff objects from Write/Edit/MultiEdit tool inputs with per-edit hashes."""
    diffs: list[FileDiff] = []
    edit_seq_by_path: dict[str, int] = {}

    for tc in tool_calls:
        name = tc.tool_name
        inp = tc.tool_input
        file_path = inp.get("file_path", "")
        if not file_path:
            continue

        seq = edit_seq_by_path.get(file_path, 0)
        edit_seq_by_path[file_path] = seq + 1

        if name == "Write":
            content = inp.get("content", "")
            unified = "".join(
                difflib.unified_diff(
                    [],
                    content.splitlines(keepends=True),
                    fromfile=f"a/{file_path}",
                    tofile=f"b/{file_path}",
                )
            )
            after_sha = (
                hashlib.sha256(content.encode("utf-8")).hexdigest() if content is not None else None
            )
            diffs.append(
                FileDiff(
                    path=file_path,
                    before=None,
                    after=content,
                    unified_diff=unified,
                    timestamp=tc.timestamp,
                    before_sha256=None,
                    after_sha256=after_sha,
                    hash_source="write_content",
                    line_basis="file",
                    tool_call_id=tc.tool_use_id,
                    edit_seq=seq,
                )
            )

        elif name == "Edit":
            old_string = inp.get("old_string", "")
            new_string = inp.get("new_string", "")
            snippet_diff = "".join(
                difflib.unified_diff(
                    old_string.splitlines(keepends=True),
                    new_string.splitlines(keepends=True),
                    fromfile=f"a/{file_path}",
                    tofile=f"b/{file_path}",
                )
            )
            before_sha: str | None = None
            after_sha: str | None = None
            hash_source: str | None = None
            line_basis = "snippet"
            unified = snippet_diff

            # Try to read file at cwd and reverse-apply to get full file diff
            try:
                base = Path(cwd).expanduser().resolve() if cwd else Path.cwd()
                candidate = Path(file_path).expanduser()
                target_file = (candidate if candidate.is_absolute() else base / candidate).resolve()
                if target_file.is_file() and target_file.stat().st_size <= 5_242_880:
                    with open(target_file, encoding="utf-8", errors="replace") as f:
                        curr = f.read()
                    after_sha = hashlib.sha256(curr.encode("utf-8")).hexdigest()
                    if new_string and curr.count(new_string) == 1:
                        prev = curr.replace(new_string, old_string, 1)
                        before_sha = hashlib.sha256(prev.encode("utf-8")).hexdigest()
                        full_diff, basis = read_cache.build_file_relative_unified_diff(
                            file_path, prev, curr
                        )
                        if full_diff:
                            unified = full_diff
                            line_basis = basis
                            hash_source = "reverse_applied"
            except Exception:
                pass

            diffs.append(
                FileDiff(
                    path=file_path,
                    before=old_string,
                    after=new_string,
                    unified_diff=unified,
                    timestamp=tc.timestamp,
                    before_sha256=before_sha,
                    after_sha256=after_sha,
                    hash_source=hash_source,
                    line_basis=line_basis,
                    tool_call_id=tc.tool_use_id,
                    edit_seq=seq,
                )
            )

        elif name == "MultiEdit":
            edits = inp.get("edits", [])
            for sub_idx, edit in enumerate(edits):
                old_string = edit.get("old_string", "")
                new_string = edit.get("new_string", "")
                unified = "".join(
                    difflib.unified_diff(
                        old_string.splitlines(keepends=True),
                        new_string.splitlines(keepends=True),
                        fromfile=f"a/{file_path}",
                        tofile=f"b/{file_path}",
                    )
                )
                diffs.append(
                    FileDiff(
                        path=file_path,
                        before=old_string,
                        after=new_string,
                        unified_diff=unified,
                        timestamp=tc.timestamp,
                        before_sha256=None,
                        after_sha256=None,
                        hash_source=None,
                        line_basis="snippet",
                        tool_call_id=tc.tool_use_id,
                        edit_seq=seq + sub_idx,
                    )
                )
            if edits:
                edit_seq_by_path[file_path] = seq + len(edits)

    return diffs


def _build_fallback_messages(
    events: list[dict], last_assistant_message: str = "", assistant_timestamp: str = ""
) -> list[dict]:
    """Build a valid partial conversation when Claude's transcript is unavailable."""
    messages = [
        {
            "role": "user",
            "content": event.get("prompt", ""),
            "timestamp": event.get("timestamp", ""),
        }
        for event in events
        if event.get("event_type") == "UserPromptSubmit" and event.get("prompt")
    ]
    if last_assistant_message:
        messages.append(
            {
                "role": "assistant",
                "content": last_assistant_message,
                "timestamp": assistant_timestamp,
            }
        )
    return messages


def _build_fallback_tool_calls(events: list[dict]) -> list[ToolCall]:
    """Pair Claude hook events by provider tool ID without collapsing calls."""
    pending: dict[str, dict] = {}
    calls: list[ToolCall] = []
    anonymous_counter = 0

    for event in events:
        event_type = event.get("event_type")
        tool_use_id = event.get("tool_use_id")
        if event_type == "PreToolUse":
            if tool_use_id:
                pending[str(tool_use_id)] = event
            continue
        if event_type not in {"PostToolUse", "ToolFailure"}:
            continue

        pre = pending.pop(str(tool_use_id), None) if tool_use_id else None
        call_id = str(tool_use_id) if tool_use_id else f"claude-hook-{anonymous_counter}"
        anonymous_counter += not bool(tool_use_id)
        calls.append(
            ToolCall(
                tool_use_id=call_id,
                tool_name=event.get("tool_name") or (pre or {}).get("tool_name", ""),
                tool_input=(pre or {}).get("tool_input", event.get("tool_input", {})),
                tool_result=(
                    event.get("tool_response")
                    if event_type == "PostToolUse"
                    else event.get("tool_output")
                ),
                timestamp=(pre or {}).get("timestamp", event.get("timestamp", "")),
            )
        )

    for tool_use_id, pre in pending.items():
        calls.append(
            ToolCall(
                tool_use_id=tool_use_id,
                tool_name=pre.get("tool_name", ""),
                tool_input=pre.get("tool_input", {}),
                tool_result=None,
                timestamp=pre.get("timestamp", ""),
            )
        )
    return calls


def _reconcile_messages(
    transcript_messages: list[dict], fallback_messages: list[dict]
) -> list[dict]:
    """Keep transcript messages primary while adding hook-only occurrences."""
    if not transcript_messages:
        return fallback_messages
    merged = list(transcript_messages)
    remaining = [(message.get("role"), message.get("content")) for message in transcript_messages]
    remaining_roles = [message.get("role") for message in transcript_messages]
    for message in fallback_messages:
        fingerprint = (message.get("role"), message.get("content"))
        if fingerprint in remaining:
            remaining.remove(fingerprint)
            remaining_roles.remove(message.get("role"))
        elif message.get("role") in remaining_roles:
            # The transcript is authoritative when both sources describe the
            # same ordinal turn differently; adding both would be duplication.
            remaining_roles.remove(message.get("role"))
        else:
            merged.append(message)
    return sorted(merged, key=lambda message: message.get("timestamp") or "")


def _reconcile_tool_calls(
    transcript_calls: list[ToolCall], fallback_calls: list[ToolCall]
) -> list[ToolCall]:
    """Keep transcript detail and add only hook calls missing from it."""
    if not transcript_calls:
        return fallback_calls
    merged = list(transcript_calls)
    by_id = {call.tool_use_id: call for call in transcript_calls if call.tool_use_id}
    for fallback in fallback_calls:
        existing = by_id.get(fallback.tool_use_id)
        if existing is not None:
            if existing.tool_result is None and fallback.tool_result is not None:
                existing.tool_result = fallback.tool_result
            continue
        merged.append(fallback)
    return sorted(merged, key=lambda call: call.timestamp or "")


def _handoff_advisory(transcript_data, cfg: dict) -> str | None:
    """Suggest the handoff MCP tool once a session has grown large.

    Every tool result gets re-sent on every subsequent turn, so cost grows faster than
    turn/token counts alone suggest — flag well before a session reaches an extreme size.
    """
    total_tokens = (transcript_data.total_input_tokens or 0) + (
        transcript_data.total_output_tokens or 0
    )
    tool_call_count = len(transcript_data.tool_calls or [])
    token_threshold, tool_call_threshold = thresholds_from_config(cfg)

    if total_tokens < token_threshold and tool_call_count < tool_call_threshold:
        return None

    return (
        f"[rclm] Session is large (~{total_tokens:,} tokens, {tool_call_count} tool calls). "
        "Suggest `/compact focus on <topic>`, or the ReclaimLLM `handoff` tool for a fresh session."
    )


async def _upload_and_close(record: HookSessionRecord) -> UploadOutcome:
    """upload_single, then close the module-level aiohttp session before this
    asyncio.run() call's event loop is torn down. aiohttp's ClientSession is
    bound to the loop that created it, so a *later*, separate asyncio.run()
    can't close it safely -- without this, aiohttp emits "Unclosed client
    session"/"Unclosed connector" ResourceWarnings to stderr on every Stop."""
    try:
        return await upload_single(record)
    finally:
        await close_session()


def _handle_stop(
    session_id: str,
    payload: dict,
    *,
    schedule_update: bool = False,
    parent_session_id: str | None = None,
    client_session_id: str | None = None,
    title: str | None = None,
) -> None:
    with session_store.finalize_lock(session_id):
        if session_store.session_finalized(session_id):
            return
        _handle_stop_locked(
            session_id,
            payload,
            schedule_update=schedule_update,
            parent_session_id=parent_session_id,
            client_session_id=client_session_id,
            title=title,
        )


def _handle_stop_locked(
    session_id: str,
    payload: dict,
    *,
    schedule_update: bool = False,
    parent_session_id: str | None = None,
    client_session_id: str | None = None,
    title: str | None = None,
) -> None:
    now = _now()
    events = session_store.read_events(session_id)

    # Find cwd, started_at, and model from SessionStart event; use fallbacks if missing.
    cwd = payload.get("cwd", "")
    started_at = now
    session_start_model: str | None = None
    for ev in events:
        if ev.get("event_type") == "SessionStart":
            cwd = cwd or ev.get("cwd", "")
            started_at = ev.get("timestamp", now)
            session_start_model = ev.get("model")
            break

    ended_at = payload.get("timestamp", now)
    try:
        duration_s = (
            datetime.fromisoformat(ended_at) - datetime.fromisoformat(started_at)
        ).total_seconds()
    except (ValueError, TypeError):
        duration_s = 0.0
    if duration_s < THRESHOLD_ZERO_DURATION:
        duration_s = 0.0
        started_at = None
        ended_at = None
    transcript_path = payload.get("transcript_path")
    if transcript_path:
        session_store.append_event(
            session_id,
            {
                "event_type": "TranscriptPath",
                "transcript_path": transcript_path,
                "timestamp": payload.get("timestamp", now),
            },
        )
    transcript_data = transcript.parse_transcript(transcript_path)
    cfg = _config.load()
    fallback_messages = _build_fallback_messages(
        events,
        payload.get("last_assistant_message", ""),
        payload.get("timestamp", now),
    )
    fallback_tool_calls = _build_fallback_tool_calls(events)
    messages = _reconcile_messages(transcript_data.messages, fallback_messages)
    tool_calls = _reconcile_tool_calls(transcript_data.tool_calls, fallback_tool_calls)

    capture_warnings: list[str] = []
    if not transcript_path:
        capture_warnings.append("transcript_path_missing_hook_fallback")
    elif not transcript_data.messages and not transcript_data.tool_calls:
        capture_warnings.append("transcript_empty_or_unrecognized_hook_fallback")
    if not messages and not tool_calls:
        capture_warnings.append("empty_session_content")

    transcript_tool_calls = len(transcript_data.tool_calls)
    previous_hook_health = session_store.read_hook_health(session_id)
    # events now holds the whole session's history (the per-turn log is no
    # longer wiped between turns), so these are already session-cumulative —
    # do not add previous_hook_health's counts on top, or turn N+1 would
    # double-count everything through turn N. previous_hook_health is still
    # read for its status field (below, for the nudge transition check).
    pre_tool_events = sum(1 for event in events if event.get("event_type") == "PreToolUse")
    post_tool_events = sum(1 for event in events if event.get("event_type") == "PostToolUse")
    tool_failure_events = sum(1 for event in events if event.get("event_type") == "ToolFailure")
    completed_tool_events = post_tool_events + tool_failure_events
    if transcript_tool_calls == 0:
        hook_health_status = "no_tool_calls"
    elif pre_tool_events == 0 and completed_tool_events == 0:
        hook_health_status = "missing_tool_hooks"
    elif pre_tool_events == 0 or completed_tool_events == 0:
        hook_health_status = "incomplete_tool_hooks"
    else:
        hook_health_status = "healthy"

    hook_health = {
        "schema_version": 1,
        "provider": "claude",
        "session_id": session_id,
        "status": hook_health_status,
        "recorded_at": now,
        "transcript_tool_call_count": transcript_tool_calls,
        "pre_tool_use_count": pre_tool_events,
        "post_tool_use_count": post_tool_events,
        "tool_failure_count": tool_failure_events,
        "read_cache_enabled": bool(cfg.get("read_cache", False)),
    }
    try:
        session_store.write_hook_health(session_id, hook_health)
    except OSError:
        logger.exception("failed to persist Claude hook-health metadata")
    transformations = {
        event.get("tool_use_id"): event
        for event in events
        if event.get("event_type") == "ToolTransformation" and event.get("tool_use_id")
    }
    replay_read_requests = {
        event.get("tool_use_id"): event.get("replay_read_request")
        for event in events
        if event.get("event_type") == "PostToolUse"
        and event.get("tool_use_id")
        and event.get("replay_read_request")
    }
    for call in tool_calls:
        replay_read_request = replay_read_requests.get(call.tool_use_id)
        if replay_read_request:
            call.extra_fields["replay_read_request"] = replay_read_request
        transformation = transformations.get(call.tool_use_id)
        if transformation:
            for key in (
                "was_compressed",
                "compression_strategy",
                "raw_token_estimate",
                "compressed_token_estimate",
                "tokens_saved_estimate",
                "compression_ratio",
            ):
                setattr(call, key, transformation.get(key))
            call.extra_fields["compression_applied"] = transformation.get("applied", True)
            if transformation.get("measurement_kind"):
                call.extra_fields["measurement_kind"] = transformation["measurement_kind"]
            if transformation.get("file_path"):
                call.extra_fields["compression_file_path"] = transformation["file_path"]
        call.extra_fields["dlp_enabled"] = _config.dlp_enabled(cfg)
    if _config.dlp_enabled(cfg):
        dlp.reconcile_captured_tool_results(tool_calls, events)
        dlp.reconcile_captured_tool_inputs(tool_calls, events)
    file_diffs = _extract_file_diffs_from_tool_calls(tool_calls, cwd=cwd)

    # Compute analytics from tool calls and file diffs.
    analytics = compute_session_analytics(tool_calls, file_diffs)
    # events now holds the whole session's history, so this is already the
    # session-cumulative summary — do not also merge in the separately
    # persisted mechanism_savings_state, or turn N+1 would double-count
    # every prior turn's savings on top of themselves.
    turn_mechanism_savings = aggregate_mechanism_savings(events)
    brevity_event = next((ev for ev in events if ev.get("event_type") == "BrevityInjected"), None)
    if brevity_event:
        turn_mechanism_savings = turn_mechanism_savings or {}
        turn_mechanism_savings["brevity"] = {
            "enabled": True,
            "instruction_hash": brevity_event.get("instruction_hash"),
            "instruction_tokens": brevity_event.get("instruction_tokens"),
        }
    mechanism_savings = merge_mechanism_savings(turn_mechanism_savings)

    record = HookSessionRecord(
        session_id=session_id,
        cwd=cwd,
        started_at=started_at,
        ended_at=ended_at,
        duration_s=duration_s,
        transcript_path=transcript_path,
        model=_session_model(session_id, payload, transcript_data.model, session_start_model),
        messages=messages,
        tool_calls=tool_calls,
        file_diffs=file_diffs,
        total_input_tokens=transcript_data.total_input_tokens,
        total_output_tokens=transcript_data.total_output_tokens,
        cache_read_tokens=transcript_data.cache_read_tokens,
        cache_creation_tokens=transcript_data.cache_creation_tokens,
        usage_source=transcript_data.usage_source,
        tool_token_stats=analytics.get("tool_token_stats"),
        tool_call_count=analytics.get("tool_call_count"),
        unique_files_modified=analytics.get("unique_files_modified"),
        dominant_tool=analytics.get("dominant_tool"),
        mechanism_savings=mechanism_savings,
        hook_policy_snapshot=bootstrap.policy_snapshot_from_events(events, "claude"),
        title=title or _session_title(session_id, payload, events),
        **native_metadata(
            _agent_client(session_id, payload),
            adapter_name=_adapter_name(session_id, payload),
            model=_session_model(session_id, payload, transcript_data.model, session_start_model),
            provider=("xai" if _agent_client(session_id, payload) == "grok_cli" else "anthropic"),
            agent_client_version=(
                payload.get("agent_client_version")
                or payload.get("claude_version")
                or payload.get("version")
            ),
            capabilities=dict(CLAUDE_CAPTURE_CAPABILITIES),
            warnings=capture_warnings,
            extra_fields={
                **(payload.get("extra_fields") or {}),
                "client_session_id": client_session_id or session_id,
                **(
                    {"parent_session_id": parent_session_id}
                    if parent_session_id is not None
                    else {}
                ),
            },
        ),
    )

    outcome = asyncio.run(_upload_and_close(record))
    # Some focused tests and third-party integrations still monkeypatch the
    # legacy None-returning uploader. Treat that compatibility shape as safe;
    # production uploaders return UploadOutcome explicitly.
    cleanup_safe = bool(getattr(outcome, "cleanup_safe", outcome is None))
    session_store.append_event(
        session_id,
        {"event_type": "NativeUploadOutcome", "cleanup_safe": cleanup_safe, "timestamp": now},
    )
    if mechanism_savings:
        try:
            session_store.write_mechanism_savings_state(session_id, mechanism_savings)
        except OSError:
            logger.exception("failed to persist cumulative mechanism savings")
    if schedule_update:
        schedule_session_end_update()

    stop_context_blocks: list[str] = []
    if (
        hook_health_status == "missing_tool_hooks"
        and previous_hook_health.get("status") != "missing_tool_hooks"
    ):
        stop_context_blocks.append(
            "[rclm] Hook health warning: Claude's transcript contains "
            f"{transcript_tool_calls} tool call(s), but ReclaimLLM received no PreToolUse or "
            "PostToolUse events. Read cache and other tool-level mechanisms were inactive. "
            "Run Claude with `--debug hooks` and verify the tool hooks in "
            "`~/.claude/settings.json`."
        )

    if cfg.get("handoff_advisor", False) and not session_store.has_marker(
        session_id,
        HANDOFF_ADVISOR_MARKER,
    ):
        advisory = _handoff_advisory(transcript_data, cfg)
        if advisory:
            session_store.write_marker(session_id, HANDOFF_ADVISOR_MARKER)
            stop_context_blocks.append(advisory)

    if stop_context_blocks:
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "Stop",
                        "additionalContext": "\n\n".join(stop_context_blocks),
                    }
                }
            )
        )

    # Clean up any DLP temp files created during this session.
    for ev in events:
        if ev.get("event_type") == "DLPTempFile":
            with contextlib.suppress(OSError):
                os.unlink(ev["path"])

    # Do NOT clear the session's event log here: Stop fires at the end of
    # every turn, not just session end, and this log is where SessionStart
    # (needed above to compute started_at) lives. Wiping it per-turn made
    # every turn after the first fall back to started_at=now(), read as a
    # near-zero duration, and null out started_at/ended_at on upload.
    # Full cleanup (including the event log) happens once, in
    # _handle_session_end, on the host's actual final session-end event.


_SUBAGENT_TRANSCRIPT_RETRY_ATTEMPTS = 5
_SUBAGENT_TRANSCRIPT_RETRY_DELAY_S = 0.15
_child_session_id = child_session_id


def _subagents_dir_from_transcript(transcript_path: str | None) -> Path | None:
    """Claude stores agent JSONL under `{session_stem}/subagents/` next to the parent transcript."""
    if not transcript_path:
        return None
    parent_transcript = Path(transcript_path).expanduser()
    candidate = parent_transcript.with_suffix("") / "subagents"
    return candidate if candidate.is_dir() else None


def _read_agent_meta(agent_transcript_path: Path) -> dict:
    meta_path = agent_transcript_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        # Claude names these `agent-<id>.jsonl` with sidecar `agent-<id>.meta.json`.
        meta_path = agent_transcript_path.parent / f"{agent_transcript_path.stem}.meta.json"
    if not meta_path.is_file():
        return {}
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _parse_agent_transcript_with_retry(transcript_path: str) -> transcript.TranscriptData:
    """Read a subagent transcript, retrying briefly while Claude flushes the JSONL."""
    path = str(Path(transcript_path).expanduser())
    data = transcript.TranscriptData()
    for attempt in range(_SUBAGENT_TRANSCRIPT_RETRY_ATTEMPTS):
        data = transcript.parse_transcript(path)
        if data.messages or data.tool_calls:
            return data
        if attempt + 1 < _SUBAGENT_TRANSCRIPT_RETRY_ATTEMPTS:
            time.sleep(_SUBAGENT_TRANSCRIPT_RETRY_DELAY_S)
    return data


def _upload_subagent_session(
    parent_session_id: str,
    agent_id: str,
    agent_transcript_path: str,
    *,
    payload: dict | None = None,
    agent_type: str | None = None,
) -> bool:
    """Upload one child session when the agent transcript has real content.

    Returns True when an upload was attempted. Skips Claude's internal /
    progress-only SubagentStop events that have no parseable transcript
    (those previously created empty ReclaimLLM sessions).
    """
    path = Path(agent_transcript_path).expanduser()
    if not path.is_file():
        return False

    data = _parse_agent_transcript_with_retry(str(path))
    if not data.messages and not data.tool_calls:
        return False

    meta = _read_agent_meta(path)
    resolved_agent_type = (
        agent_type
        or (payload or {}).get("agent_type")
        or meta.get("agentType")
        or meta.get("agent_type")
    )
    description = meta.get("description")
    child_session_id = _child_session_id(parent_session_id, agent_id)
    child_payload = dict(payload or {})
    # Prefer the flushed agent transcript over last_assistant_message-only fallback.
    child_payload.pop("last_assistant_message", None)
    child_payload["transcript_path"] = str(path)
    child_payload["extra_fields"] = {
        **(child_payload.get("extra_fields") or {}),
        "original_conversation_id": f"{parent_session_id}:subagent:{agent_id}",
        "agent_type": resolved_agent_type,
        **(
            {"agent_description": description}
            if isinstance(description, str) and description
            else {}
        ),
        **({"is_fork": True} if meta.get("isFork") else {}),
    }
    _handle_stop(
        child_session_id,
        child_payload,
        parent_session_id=parent_session_id,
        client_session_id=str(agent_id),
        title=description if isinstance(description, str) else None,
    )
    return True


def _resolve_transcript_path(session_id: str, payload: dict) -> str | None:
    path = payload.get("transcript_path")
    if isinstance(path, str) and path:
        return path
    for event in reversed(session_store.read_events(session_id)):
        if event.get("event_type") == "TranscriptPath" and event.get("transcript_path"):
            return str(event["transcript_path"])
    return None


def _backfill_subagent_transcripts(parent_session_id: str, payload: dict) -> None:
    """Re-upload any on-disk agent transcripts after the parent session ends.

    SubagentStop often fires before Claude finishes flushing agent JSONL, and
    some internal agents fire SubagentStop with no durable transcript at all.
    SessionEnd is the last chance to capture real fork/agent work.
    """
    subagents_dir = _subagents_dir_from_transcript(
        _resolve_transcript_path(parent_session_id, payload)
    )
    if subagents_dir is None:
        return
    for agent_path in sorted(subagents_dir.glob("agent-*.jsonl")):
        if agent_path.name.endswith(".meta.json"):
            continue
        agent_id = agent_path.stem.removeprefix("agent-")
        if not agent_id:
            continue
        try:
            _upload_subagent_session(
                parent_session_id,
                agent_id,
                str(agent_path),
                payload=payload,
            )
        except Exception:
            logger.exception(
                "failed to backfill subagent transcript %s for parent %s",
                agent_path,
                parent_session_id,
            )


def _handle_session_end(session_id: str, payload: dict) -> None:
    """Backfill subagents, then clean state after upload/quarantine was confirmed."""
    with session_store.finalize_lock(session_id):
        _handle_session_end_locked(session_id, payload)


def _handle_session_end_locked(session_id: str, payload: dict) -> None:
    try:
        _backfill_subagent_transcripts(session_id, payload)
    except Exception:
        logger.exception("subagent backfill failed for session %s", session_id)

    events = session_store.read_events(session_id)
    for event in events:
        if event.get("event_type") == "DLPTempFile":
            with contextlib.suppress(OSError):
                os.unlink(event["path"])
    last_outcome = next(
        (event for event in reversed(events) if event.get("event_type") == "NativeUploadOutcome"),
        None,
    )
    has_capture = any(
        event.get("event_type")
        in {"UserPromptSubmit", "PreToolUse", "PostToolUse", "PostToolUseFailure", "ToolFailure"}
        for event in events
    )
    if has_capture and not (last_outcome and last_outcome.get("cleanup_safe") is True):
        _handle_stop_locked(session_id, payload, schedule_update=False)
        events = session_store.read_events(session_id)
        last_outcome = next(
            (
                event
                for event in reversed(events)
                if event.get("event_type") == "NativeUploadOutcome"
            ),
            None,
        )
    if last_outcome and last_outcome.get("cleanup_safe") is True:
        session_store.cleanup(session_id)
        session_store.mark_session_finalized(session_id)


def _handle_subagent_stop(parent_session_id: str, payload: dict) -> None:
    """Finalize a stable child session without overwriting the parent session."""
    agent_id = payload.get("agent_id")
    session_store.append_event(
        parent_session_id,
        {
            "event_type": "SubagentStop",
            "agent_id": agent_id,
            "agent_type": payload.get("agent_type"),
            "timestamp": payload.get("timestamp", _now()),
        },
    )
    if not agent_id:
        return
    agent_transcript_path = payload.get("agent_transcript_path")
    if not agent_transcript_path:
        return
    _upload_subagent_session(
        parent_session_id,
        str(agent_id),
        agent_transcript_path,
        payload=payload,
        agent_type=payload.get("agent_type"),
    )


_HANDLERS = {
    "SessionStart": _handle_session_start,
    "SessionEnd": _handle_session_end,
    "PreToolUse": _handle_pre_tool_use,
    "PostToolUse": _handle_post_tool_use,
    "PostToolUseFailure": _handle_post_tool_use_failure,
    "UserPromptSubmit": _handle_user_prompt_submit,
    "Stop": lambda session_id, payload: _handle_stop(
        session_id,
        payload,
        schedule_update=True,
    ),
    "SubagentStop": _handle_subagent_stop,
}


def _is_cursor_payload(payload: dict) -> bool:
    """Return True when Cursor invokes Claude hooks via third-party hook compatibility."""
    if is_grok_hook_payload(payload):
        return False
    if payload.get("cursor_version") or "workspace_roots" in payload:
        return True
    for key in ("transcript_path", "agent_transcript_path"):
        path = payload.get(key)
        if isinstance(path, str):
            normalized = path.replace("\\", "/")
            if "/.cursor/projects/" in normalized:
                return True
            if "/agent-transcripts/" in normalized and "/.grok/" not in normalized:
                return True
    return False


def _payload_model(session_id: str, payload: dict) -> str:
    model = payload.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    if is_grok_hook_payload(payload) or grok_session_exists(session_id):
        return grok_session_model(session_id) or "grok-unknown"
    return "claude-unknown"


def _session_model(
    session_id: str,
    payload: dict,
    transcript_model: str | None,
    session_start_model: str | None,
) -> str:
    if transcript_model:
        return transcript_model
    if session_start_model and session_start_model not in {"claude-unknown", "grok-unknown"}:
        return session_start_model
    if is_grok_hook_payload(payload) or grok_session_exists(session_id):
        return grok_session_model(session_id) or session_start_model or "grok-unknown"
    return session_start_model or "claude-unknown"


def _session_title(session_id: str, payload: dict, events: list[dict]) -> str | None:
    if not (is_grok_hook_payload(payload) or grok_session_exists(session_id)):
        return None
    title = grok_session_title(session_id)
    if title:
        return title
    for event in events:
        prompt = event.get("prompt")
        if (
            event.get("event_type") == "UserPromptSubmit"
            and isinstance(prompt, str)
            and prompt.strip()
        ):
            return prompt.strip()[:200]
    return None


def _agent_client(session_id: str, payload: dict) -> str:
    if is_grok_hook_payload(payload) or grok_session_exists(session_id):
        return "grok_cli"
    return "claude_code"


def _adapter_name(session_id: str, payload: dict) -> str:
    if is_grok_hook_payload(payload) or grok_session_exists(session_id):
        return "grok_hooks"
    return "claude_code_hooks"


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: rclm-claude-hooks <EventName>", file=sys.stderr)
        sys.exit(0)

    event_name = sys.argv[1]
    handler = _HANDLERS.get(event_name)
    if handler is None:
        # Unknown event; do nothing.
        sys.exit(0)

    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        logger.warning(
            "rclm-claude-hooks: could not parse stdin JSON for event %s",
            event_name,
        )
        sys.exit(0)

    if isinstance(payload, dict) and _is_cursor_payload(payload):
        sys.exit(0)

    session_id = payload.get("session_id") or payload.get("sessionId") or "unknown"

    try:
        with hook_health.track("claude", event_name):
            handler(session_id, payload)
    except Exception:
        logger.exception(
            "rclm-claude-hooks: unhandled error in handler for event %s",
            event_name,
        )

    sys.exit(0)
