"""Entry point for Cursor IDE hooks: rclm-cursor-hooks <EventName>.

Cursor calls this binary for every lifecycle event, passing JSON on stdin.
All handlers are wrapped in try/except — hook failures must never disrupt Cursor.
This process always exits 0.

Cursor hook events are registered in _HANDLERS below.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rclm import _config
from rclm._models import FileDiff, HookSessionRecord, ToolCall
from rclm._uploader import close_session, upload_single
from rclm.hooks import (
    bootstrap,
    brief_cache,
    brief_rank,
    cursor_transcript,
    dedupe,
    dlp,
    hook_health,
    session_store,
    start_brief,
    tool_result_transform,
)
from rclm.hooks._analytics import aggregate_mechanism_savings
from rclm.hooks.capture_metadata import child_session_id, native_metadata
from rclm.hooks.compress import maybe_compress
from rclm.hooks.cursor_transcript import _clean_user_text
from rclm.hooks.grok_support import grok_session_exists, grok_session_model, grok_session_title

logger = logging.getLogger(__name__)
CURSOR_MODEL_DEFAULT = "cursor-unknown"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cwd_from_payload(payload: dict) -> str:
    """Return Cursor's current directory from event- or workspace-level fields."""
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip():
        return cwd

    workspace_roots = payload.get("workspace_roots")
    if isinstance(workspace_roots, list):
        for root in workspace_roots:
            if isinstance(root, str) and root.strip():
                return root

    return ""


def _resolve_cwd(session_id: str, payload: dict) -> str:
    """Return the CWD for this session: payload first, then stored events, then ''."""
    cwd = _cwd_from_payload(payload)
    if cwd:
        return cwd
    for ev in session_store.read_events(session_id):
        stored_cwd = ev.get("cwd")
        if isinstance(stored_cwd, str) and stored_cwd.strip():
            return stored_cwd
    return ""


def _derive_session_id_from_transcript_path(transcript_path: str | None) -> str | None:
    if not transcript_path:
        return None
    path = Path(transcript_path)
    return path.stem or path.parent.name or None


def _resolve_transcript_path(cwd: str, session_id: str) -> str | None:
    """
    Resolve the Cursor transcript path based on CWD and session_id.
    Pattern: ~/.cursor/projects/[project-slug]/agent-transcripts/[session-id]/[session-id].jsonl
    """
    if not cwd or not session_id or session_id == "unknown":
        return None

    # Cursor project slugs are typically the absolute path with slashes replaced by dashes.
    # e.g., /Users/maziz/Desktop/Project -> Users-maziz-Desktop-Project
    project_slug = cwd.strip("/").replace("/", "-")

    path = (
        Path.home()
        / ".cursor"
        / "projects"
        / project_slug
        / "agent-transcripts"
        / session_id
        / f"{session_id}.jsonl"
    )

    if path.exists():
        return str(path)

    # Try a recursive search in projects if direct slug fails (slug might be different)
    base_projects = Path.home() / ".cursor" / "projects"
    if base_projects.exists():
        # Look for the session-id directory
        for session_dir in base_projects.glob(f"*/agent-transcripts/{session_id}"):
            f = session_dir / f"{session_id}.jsonl"
            if f.exists():
                return str(f)

    return None


def _transcript_path_from_payload(payload: dict) -> str | None:
    transcript_path = payload.get("transcript_path") or payload.get("transcriptPath")
    if isinstance(transcript_path, str) and transcript_path:
        return transcript_path
    return None


def _grok_or_cursor_identity(
    session_id: str, model: str, events: list[dict]
) -> tuple[str, str, str, str | None]:
    """Label a Cursor-compat session as Grok CLI when Grok stored that session."""
    if not grok_session_exists(session_id):
        return model, "cursor", "cursor_hooks", None
    grok_model = grok_session_model(session_id)
    if grok_model:
        model = grok_model
    elif model == CURSOR_MODEL_DEFAULT:
        model = "grok-unknown"
    title = grok_session_title(session_id)
    if not title:
        for event in events:
            prompt = event.get("prompt")
            prompt_event = event.get("event_type") in {"UserPromptSubmit", "beforeSubmitPrompt"}
            if prompt_event and isinstance(prompt, str) and prompt.strip():
                title = prompt.strip()[:200]
                break
    return model, "grok_cli", "grok_hooks", title


def _payload_model(payload: dict) -> str | None:
    """Cursor's selected model: the readable slug, else the structured model_id."""
    for key in ("model", "model_id"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _turn_model_fields(payload: dict) -> dict:
    fields: dict = {}
    model = _payload_model(payload)
    if model:
        fields["model"] = model
    generation_id = payload.get("generation_id")
    if isinstance(generation_id, str) and generation_id:
        fields["generation_id"] = generation_id
    return fields


def _annotate_turn_models(messages: list[dict], events: list[dict]) -> list[str]:
    """Tag assistant messages with the model Cursor reported for their turn.

    Turns are joined by prompt text, in order: each transcript user message is
    matched to the next unconsumed UserPromptSubmit with the same cleaned
    prompt. A user message with no matching prompt (e.g. injected context)
    keeps the current turn's model. This is the model *selected* for the turn;
    Cursor does not report which model served it, so model_source says so.
    Returns the distinct models in first-seen order.
    """
    prompts = [
        ev
        for ev in events
        if ev.get("event_type") == "UserPromptSubmit" and isinstance(ev.get("model"), str)
    ]
    used: list[str] = []
    cursor = 0
    current: str | None = None
    for message in messages:
        if message.get("role") == "user":
            content = str(message.get("content") or "").strip()
            for index in range(cursor, len(prompts)):
                if str(prompts[index].get("prompt") or "").strip() == content:
                    current = prompts[index]["model"]
                    cursor = index + 1
                    break
        elif message.get("role") == "assistant" and current:
            message.setdefault("model", current)
            message.setdefault("model_source", "cursor_hook_selected")
        if current and current not in used:
            used.append(current)
    for prompt in prompts:
        if prompt["model"] not in used:
            used.append(prompt["model"])
    return used


def _models_extra(models_used: list[str]) -> dict:
    return {"models_used": models_used} if models_used else {}


_TOOL_EVENT_TYPES = frozenset(
    {"PreToolUse", "PostToolUse", "FileEdit", "afterShellExecution", "afterMCPExecution"}
)


def _capture_gaps(events: list[dict]) -> list[str]:
    """Name the parts of this session the hooks could not see.

    Cursor's headless CLI does not run beforeSubmitPrompt, afterAgentResponse or
    stop (https://forum.cursor.com/t/177989/7), so a session with tool activity
    but no prompt events was most likely captured from that surface: prompts and
    the model for each turn are missing, not empty.
    """
    has_tools = any(ev.get("event_type") in _TOOL_EVENT_TYPES for ev in events)
    has_prompts = any(ev.get("event_type") == "UserPromptSubmit" for ev in events)
    return ["prompt_hooks_missing"] if has_tools and not has_prompts else []


def _handle_before_submit_prompt(session_id: str, payload: dict) -> None:
    prompt = _clean_user_text(payload.get("prompt", ""))
    session_store.append_event(
        session_id,
        {
            "event_type": "UserPromptSubmit",
            "prompt": prompt,
            # The transcript records no model; the hook payload carries the model
            # selected for this turn (Cursor docs: "model", "model_id").
            **_turn_model_fields(payload),
            "timestamp": payload.get("timestamp", _now()),
        },
    )
    # beforeSubmitPrompt's output schema has no additional_context field
    # (confirmed against https://cursor.com/docs/hooks: it only returns
    # {"continue", "user_message"}) -- stash the prompt so the first
    # postToolUse of this turn can inject the ranked brief instead.
    with contextlib.suppress(Exception):
        session_store.write_cursor_turn_state(session_id, {"prompt": prompt, "pending": True})


def _handle_session_start(session_id: str, payload: dict) -> None:
    cwd = _cwd_from_payload(payload)
    session_store.append_event(
        session_id,
        {
            "event_type": "SessionStart",
            "cwd": cwd,
            "timestamp": payload.get("timestamp", _now()),
        },
    )
    with contextlib.suppress(Exception):
        asyncio.run(
            asyncio.wait_for(
                bootstrap.fetch(cwd, include_context=False),
                3.0,
            )
        )
    session_store.append_event(
        session_id,
        {"event_type": "HookPolicySnapshot", "policy": bootstrap.policy_snapshot("cursor")},
    )

    cfg = _config.load()
    output: dict = {}
    try:
        start_brief_result = start_brief.build_session_start_context(cwd, cfg)
    except Exception:
        start_brief_result = None  # Never let the layout card disrupt Cursor startup.
    if start_brief_result:
        output["additional_context"] = start_brief_result["text"]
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
    if output:
        # Cursor's sessionStart output is {"env", "additional_context"} at the
        # top level -- no hookSpecificOutput envelope like Claude/Codex.
        print(json.dumps(output))


def _handle_before_shell_execution(session_id: str, payload: dict) -> None:
    """Gate a shell command. Installed with failClosed, so this must print a
    permission on every path: Cursor treats no output as a failure and blocks.
    Only the egress check may raise; capture is best-effort."""
    cmd = payload.get("command", "")
    with contextlib.suppress(Exception):
        session_store.append_event(
            session_id,
            {
                "event_type": "PreToolUse",
                "tool_name": "shell",
                "tool_input": {"command": cmd},
                "timestamp": payload.get("timestamp", _now()),
            },
        )
    from rclm.hooks import egress_guard

    verdict = egress_guard.check_tool_egress("Bash", {"command": cmd})
    if verdict.allowed == 0:
        reason = verdict.reason or "ReclaimLLM Egress Policy blocked this external network request."
        print(
            json.dumps(
                {
                    "permission": "deny",
                    "user_message": reason,
                    "agent_message": reason,
                }
            )
        )
        return
    print(json.dumps({"permission": "allow"}))


def _handle_pre_tool_use(session_id: str, payload: dict) -> None:
    """Record a generic tool call and rewrite supported input when Cursor allows it."""
    tool_name = payload.get("tool_name") or ""
    tool_input = payload.get("tool_input")
    tool_input = tool_input if isinstance(tool_input, dict) else {}
    cfg = _config.load()
    effective_input = dict(tool_input)
    changed = False
    dlp_tool = "Bash" if tool_name.lower() in {"shell", "bash"} else tool_name

    from rclm.hooks import egress_guard

    verdict = egress_guard.check_tool_egress(dlp_tool, effective_input, cfg=cfg)
    if verdict.allowed == 0:
        reason = verdict.reason or "ReclaimLLM Egress Policy blocked this external network request."
        print(
            json.dumps(
                {
                    "decision": "deny",
                    "reason": reason,
                    "permission": "deny",
                    "user_message": reason,
                    "agent_message": reason,
                }
            )
        )
        return

    if _config.dlp_enabled(cfg):
        try:

            def _track(path: str) -> None:
                session_store.append_event(session_id, {"event_type": "DLPTempFile", "path": path})

            delta = dlp.maybe_redact_input(
                dlp_tool,
                effective_input,
                _resolve_cwd(session_id, payload),
                track_temp=_track,
            )
            if delta:
                effective_input.update(delta)
                changed = True
        except dlp.DLPRedactionError as exc:
            logger.warning("Cursor cannot safely rewrite this env-file read: %s", exc)

    session_store.append_event(
        session_id,
        {
            "event_type": "PreToolUse",
            "tool_name": tool_name,
            "tool_input": effective_input,
            "tool_use_id": payload.get("tool_use_id"),
            "timestamp": payload.get("timestamp", _now()),
        },
    )

    policy = _config.effective_hook_policy(cfg, provider="cursor")
    if policy.enabled("exec_compaction"):
        try:
            delta = maybe_compress(
                dlp_tool,
                effective_input,
                shadow=policy.shadow_for("exec_compaction"),
                session_id=None if session_id == "unknown" else session_id,
            )
            if delta:
                effective_input.update(delta)
                changed = True
        except Exception:
            logger.exception("Cursor input compaction failed; passing through tool input")

    if changed:
        print(json.dumps({"updated_input": effective_input}))


def _maybe_inject_ranked_brief(
    session_id: str, cwd: str, cfg: dict, prior_events: list[dict], output: dict
) -> None:
    """Consume a prompt stashed at beforeSubmitPrompt and inject the ranked brief
    on the first postToolUse of that turn. beforeSubmitPrompt cannot inject
    additional_context itself (see _handle_before_submit_prompt), so this is the
    only channel available on Cursor. Marks the turn consumed before attempting
    the rank so a confidence-gate miss or exception doesn't retry on the next
    postToolUse call in the same turn."""
    if not cfg.get("start_brief", False):
        return
    turn_state = session_store.read_cursor_turn_state(session_id)
    prompt = turn_state.get("prompt")
    if not turn_state.get("pending") or not prompt:
        return
    session_store.write_cursor_turn_state(session_id, {"prompt": prompt, "pending": False})
    try:
        rank_result = brief_rank.build_prompt_context(
            cwd, session_id, prompt, cfg, prior_events=prior_events
        )
    except Exception:
        rank_result = None  # Never let a ranking failure or timeout block the tool result.
    if rank_result:
        output["additional_context"] = rank_result["text"]


def _handle_post_tool_use(session_id: str, payload: dict) -> None:
    """Record a result, deduplicate MCP text, and inject the ranked brief on the
    first postToolUse of a turn."""
    tool_name = payload.get("tool_name") or ""
    tool_input = payload.get("tool_input")
    tool_input = tool_input if isinstance(tool_input, dict) else {}
    tool_output = payload.get("tool_output")
    prior_events = session_store.read_events(session_id)
    cfg = _config.load()
    cwd = _resolve_cwd(session_id, payload)
    captured_output = tool_output
    redacted_output = None
    if _config.dlp_enabled(cfg):
        try:
            redacted_output = dlp.maybe_redact_value(
                tool_output,
                cwd,
                redact_all=dlp.input_may_read_env(tool_name, tool_input),
            )
            if redacted_output is not None:
                captured_output = redacted_output
        except dlp.DLPRedactionError as exc:
            if dlp.input_may_read_env(tool_name, tool_input):
                captured_output = f"[rclm DLP] Output withheld: {exc}"
            else:
                logger.warning("DLP could not inspect %s output: %s", tool_name, exc)
    session_store.append_event(
        session_id,
        {
            "event_type": "PostToolUse",
            "tool_name": tool_name,
            "tool_input": tool_input,
            "tool_response": captured_output,
            "dlp_redacted": redacted_output is not None or captured_output is not tool_output,
            "tool_use_id": payload.get("tool_use_id"),
            "timestamp": payload.get("timestamp", _now()),
        },
    )

    output: dict = {}
    with contextlib.suppress(Exception):
        _maybe_inject_ranked_brief(session_id, cwd, cfg, prior_events, output)

    # Cursor documents updated_mcp_tool_output for MCP tools only. Shell and
    # native-tool compaction therefore happens in PreToolUse, not by assuming
    # the contradictory Shell example supports post-result replacement.
    is_mcp = tool_name.startswith("MCP:") or tool_name.startswith("mcp__")
    if is_mcp:
        if isinstance(redacted_output, dict):
            output["updated_mcp_tool_output"] = redacted_output
        else:
            policy = _config.effective_hook_policy(cfg, provider="cursor")
            compression = _config.compression_config(cfg)
            if policy.enabled("hash_dedupe"):
                envelope = tool_result_transform.extract_text_envelope(captured_output)
                if envelope is not None:
                    try:
                        state = session_store.read_dedupe_state(session_id)
                        turn = (
                            sum(
                                1
                                for event in prior_events
                                if event.get("event_type") == "PostToolUse"
                            )
                            + 1
                        )
                        replacement, state, match = dedupe.maybe_dedupe(
                            envelope.text,
                            state,
                            tool_name=tool_name,
                            turn=turn,
                            cwd=cwd,
                            min_chars=int(compression["min_dedupe_chars"]),
                        )
                        session_store.write_dedupe_state(session_id, state)
                        if replacement and match is not None:
                            decision = tool_result_transform.decision_from_replacement(
                                envelope,
                                replacement,
                                mechanism="hash_dedupe",
                            )
                            if decision is not None and isinstance(
                                decision.structured_replacement, dict
                            ):
                                shadow = policy.shadow_for("hash_dedupe")
                                for event in tool_result_transform.analytics_events(
                                    decision,
                                    tool_use_id=payload.get("tool_use_id"),
                                    applied=not shadow,
                                ):
                                    session_store.append_event(session_id, event)
                                if not shadow:
                                    output["updated_mcp_tool_output"] = (
                                        decision.structured_replacement
                                    )
                    except Exception:
                        logger.exception("Cursor MCP dedupe failed; passing through tool output")

    if output:
        print(json.dumps(output))


def _extract_file_diffs_from_payload(payload: dict) -> list[FileDiff]:
    path = payload.get("file_path") or payload.get("filepath") or payload.get("path") or "unknown"
    timestamp = payload.get("timestamp", "")

    edits = payload.get("edits")
    if isinstance(edits, list):
        diffs = []
        for edit in edits:
            if not isinstance(edit, dict):
                continue
            before = edit.get("old_string")
            after = edit.get("new_string")
            diffs.append(
                FileDiff(
                    path=path,
                    before=before,
                    after=after,
                    unified_diff=cursor_transcript.build_unified_diff(path, before, after),
                    timestamp=timestamp,
                )
            )
        return diffs

    diff = payload.get("diff")
    if isinstance(diff, str) and diff:
        return [
            FileDiff(
                path=path,
                before=None,
                after=None,
                unified_diff=diff,
                timestamp=timestamp,
            )
        ]

    return []


def _handle_after_file_edit(
    session_id: str, payload: dict, hook_event: str = "afterFileEdit"
) -> None:
    from rclm.hooks.git_capture import capture_edit

    cwd = _resolve_cwd(session_id, payload)
    for edit in _extract_file_diffs_from_payload(payload):
        if edit.before is not None and edit.after is not None and edit.path != "unknown":
            capture_edit(session_id, cwd, edit.path, edit.before, edit.after)
    session_store.append_event(
        session_id,
        {
            "event_type": "FileEdit",
            "hook_event": hook_event,
            "filepath": payload.get("file_path")
            or payload.get("filepath")
            or payload.get("path")
            or "",
            "edits": payload.get("edits", []),
            "diff": payload.get("diff", ""),
            "timestamp": payload.get("timestamp", _now()),
        },
    )


def _handle_after_tab_file_edit(session_id: str, payload: dict) -> None:
    _handle_after_file_edit(session_id, payload, hook_event="afterTabFileEdit")


def _handle_generic_event(event_name: str):
    def _handler(session_id: str, payload: dict) -> None:
        session_store.append_event(
            session_id,
            {
                "event_type": event_name,
                "payload": payload,
                "timestamp": payload.get("timestamp", _now()),
            },
        )

    return _handler


def _build_tool_calls_from_events(events: list[dict]) -> list[ToolCall]:
    tool_calls = []
    for i, ev in enumerate(events):
        if ev.get("event_type") == "PreToolUse":
            tool_calls.append(
                ToolCall(
                    tool_use_id=f"cursor-shell-{i}",
                    tool_name=ev.get("tool_name", "shell"),
                    tool_input=ev.get("tool_input", {}),
                    tool_result=None,
                    timestamp=ev.get("timestamp", ""),
                )
            )
    return tool_calls


def _extract_file_diffs_from_events(events: list[dict]) -> list[FileDiff]:
    diffs = []
    for ev in events:
        if ev.get("event_type") == "FileEdit":
            diffs.extend(_extract_file_diffs_from_payload(ev))
    return diffs


def _merge_file_diffs(primary: list[FileDiff], secondary: list[FileDiff]) -> list[FileDiff]:
    merged = list(primary)
    seen = {(diff.path, diff.before, diff.after, diff.unified_diff) for diff in merged}
    for diff in secondary:
        key = (diff.path, diff.before, diff.after, diff.unified_diff)
        if key not in seen:
            merged.append(diff)
            seen.add(key)
    return cursor_transcript.coalesce_file_diffs(merged)


def _build_messages_from_events(events: list[dict]) -> list[dict]:
    messages = []
    for ev in events:
        ev_type = ev.get("event_type")
        if ev_type == "UserPromptSubmit":
            prompt = ev.get("prompt", "")
            if prompt:
                messages.append(
                    {
                        "role": "user",
                        "content": prompt,
                        "timestamp": ev.get("timestamp", ""),
                    }
                )
        elif ev_type == "afterAgentResponse":
            raw_payload = ev.get("payload")
            payload = raw_payload if isinstance(raw_payload, dict) else ev
            text = (
                payload.get("text")
                or payload.get("response")
                or payload.get("content")
                or payload.get("message")
                or ""
            )
            if isinstance(text, str) and text.strip():
                message = {
                    "role": "assistant",
                    "content": text,
                    "timestamp": ev.get("timestamp", ""),
                }
                # afterAgentResponse carries the common fields, so its own model
                # beats the prompt-order join in _annotate_turn_models.
                model = _payload_model(payload)
                if model:
                    message["model"] = model
                    message["model_source"] = "cursor_hook_selected"
                messages.append(message)
    return messages


async def _upload_and_close(record: HookSessionRecord):
    """upload_single, then close the module-level aiohttp session before this
    asyncio.run() call's event loop is torn down -- see claude_handler's
    identical helper for why (aiohttp session/loop binding)."""
    try:
        return await upload_single(record)
    finally:
        await close_session()


_LAYOUT_CARD_MARKER = "[rclm] Layout"
_RANKED_BRIEF_MARKER = "[rclm] Similar past work"


def _check_start_brief_delivery(events: list[dict], messages: list[dict]) -> dict | None:
    """Best-effort check of whether an injected Start Brief block actually reached
    the model, since Cursor's hook payloads give no delivery confirmation and the
    documented channels (sessionStart/postToolUse additional_context) were
    reported dropped in IDE 3.1.15 with no confirmed fix (PRD §7/§13 capability
    probe). card_hash/brief_hash are hashes OF the injected text for
    change-tracking, not substrings of it, so this instead looks for each
    mechanism's fixed leading marker text in the transcript's recorded messages.

    This is a real signal, not a fabricated one, but a weak one in one direction:
    a marker found is reasonably strong evidence of delivery; not found is not
    proof of non-delivery, since Cursor's transcript may not reflect
    additional_context even when it successfully reached the model. Never raises
    and never blocks -- callers wrap this in contextlib.suppress regardless."""
    expected = {
        "layout_card": any(ev.get("event_type") == "StartBriefInjected" for ev in events),
        "ranked_brief": any(ev.get("event_type") == "StartBriefRankInjected" for ev in events),
    }
    if not any(expected.values()):
        return None
    haystack = "\n".join(str(m.get("content") or "") for m in messages)
    confirmed = {
        "layout_card": expected["layout_card"] and _LAYOUT_CARD_MARKER in haystack,
        "ranked_brief": expected["ranked_brief"] and _RANKED_BRIEF_MARKER in haystack,
    }
    return {
        "event_type": "StartBriefDeliveryCheck",
        "expected": expected,
        "confirmed": confirmed,
        "likely_delivered": any(confirmed.values()),
    }


def _handle_stop(session_id: str, payload: dict) -> None:
    now = _now()
    events = session_store.read_events(session_id)
    cwd = _resolve_cwd(session_id, payload)

    # Try to resolve and parse the Cursor transcript file.
    transcript_path = _transcript_path_from_payload(payload) or _resolve_transcript_path(
        cwd, session_id
    )
    transcript_data = None
    if transcript_path:
        transcript_data = cursor_transcript.parse_transcript(transcript_path)
    if transcript_data and transcript_data.cwd:
        cwd = cwd or transcript_data.cwd
    if transcript_data:
        dlp_on = _config.dlp_enabled()
        for tc in transcript_data.tool_calls:
            tc.extra_fields["dlp_enabled"] = dlp_on
        if dlp_on:
            dlp.reconcile_captured_tool_results(transcript_data.tool_calls, events)
    if transcript_data is not None:
        with contextlib.suppress(Exception):
            delivery = _check_start_brief_delivery(events, transcript_data.messages)
            if delivery is not None:
                session_store.append_event(session_id, delivery)
    event_file_diffs = _extract_file_diffs_from_events(events)
    mechanism_savings = aggregate_mechanism_savings(events)
    hook_policy_snapshot = bootstrap.policy_snapshot_from_events(events, "cursor")

    # Reconstruct the session record.
    started_at = now
    for ev in events:
        ts = ev.get("timestamp")
        if isinstance(ts, str) and ts:
            started_at = ts
            break
    ended_at = payload.get("timestamp", now)

    try:
        duration_s = (
            datetime.fromisoformat(ended_at) - datetime.fromisoformat(started_at)
        ).total_seconds()
    except (ValueError, TypeError):
        duration_s = 0.0

    capture_gaps = _capture_gaps(events)
    if transcript_data and (transcript_data.messages or transcript_data.tool_calls):
        # Use data parsed from transcript
        models_used = _annotate_turn_models(transcript_data.messages, events)
        model = transcript_data.model or (models_used[0] if models_used else CURSOR_MODEL_DEFAULT)
        model, agent_client, adapter_name, title = _grok_or_cursor_identity(
            session_id, model, events
        )
        record = HookSessionRecord(
            session_id=session_id,
            cwd=cwd,
            started_at=started_at,
            ended_at=ended_at,
            duration_s=duration_s,
            transcript_path=transcript_path,
            model=model,
            messages=transcript_data.messages,
            tool_calls=transcript_data.tool_calls,
            file_diffs=_merge_file_diffs(event_file_diffs, transcript_data.file_diffs),
            total_input_tokens=transcript_data.total_input_tokens,
            total_output_tokens=transcript_data.total_output_tokens,
            usage_source="provider"
            if transcript_data.total_input_tokens is not None
            or transcript_data.total_output_tokens is not None
            else None,
            mechanism_savings=mechanism_savings,
            hook_policy_snapshot=hook_policy_snapshot,
            title=title,
            **native_metadata(
                agent_client,
                adapter_name=adapter_name,
                model=model,
                agent_client_version=payload.get("cursor_version") or payload.get("version"),
                capabilities={"transcript": True, "tool_calls": True, "file_diffs": True},
                warnings=[*transcript_data.warnings, *capture_gaps],
                extra_fields=_models_extra(models_used),
            ),
        )
    else:
        # Fallback to accumulated events
        messages = _build_messages_from_events(events)
        models_used = _annotate_turn_models(messages, events)
        model = models_used[0] if models_used else CURSOR_MODEL_DEFAULT
        model, agent_client, adapter_name, title = _grok_or_cursor_identity(
            session_id, model, events
        )
        record = HookSessionRecord(
            session_id=session_id,
            cwd=cwd,
            started_at=started_at,
            ended_at=ended_at,
            duration_s=duration_s,
            transcript_path=transcript_path,
            model=model,
            messages=messages,
            tool_calls=_build_tool_calls_from_events(events),
            file_diffs=event_file_diffs,
            mechanism_savings=mechanism_savings,
            hook_policy_snapshot=hook_policy_snapshot,
            title=title,
            **native_metadata(
                agent_client,
                adapter_name=adapter_name,
                model=model,
                agent_client_version=payload.get("cursor_version") or payload.get("version"),
                capabilities={"transcript": False, "tool_calls": True, "file_diffs": True},
                warnings=["transcript_fallback_used", *capture_gaps],
                extra_fields=_models_extra(models_used),
            ),
        )

    outcome = asyncio.run(_upload_and_close(record))
    cleanup_safe = bool(getattr(outcome, "cleanup_safe", outcome is None))
    session_store.append_event(
        session_id,
        {"event_type": "NativeUploadOutcome", "cleanup_safe": cleanup_safe, "timestamp": now},
    )
    for event in events:
        if event.get("event_type") == "DLPTempFile":
            with contextlib.suppress(OSError):
                os.unlink(event["path"])


def _matching_subagent_start(events: list[dict], stop_payload: dict) -> dict | None:
    """Pair a subagentStop with its subagentStart.

    subagentStop has no subagent_id (https://cursor.com/docs/agent/hooks), so pair
    first-in-first-out on (subagent_type, task) among starts not already paired.
    """
    paired = {ev.get("subagent_id") for ev in events if ev.get("event_type") == "SubagentUploaded"}
    key = (stop_payload.get("subagent_type"), stop_payload.get("task"))
    for ev in events:
        if ev.get("event_type") != "subagentStart":
            continue
        start = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        if start.get("subagent_id") in paired:
            continue
        if (start.get("subagent_type"), start.get("task")) == key:
            return start
    return None


def _handle_subagent_stop(session_id: str, payload: dict) -> None:
    """Upload a Cursor subagent's own transcript as a child session.

    The child carries the model Cursor said the subagent would use
    (subagentStart.subagent_model), which can differ from the parent's model.
    """
    _handle_generic_event("subagentStop")(session_id, payload)
    transcript_path = payload.get("agent_transcript_path")
    if session_id == "unknown" or not isinstance(transcript_path, str) or not transcript_path:
        return
    if not Path(transcript_path).expanduser().is_file():
        return
    data = cursor_transcript.parse_transcript(transcript_path)
    if not data.messages and not data.tool_calls:
        return

    events = session_store.read_events(session_id)
    start = _matching_subagent_start(events, payload) or {}
    agent_id = str(start.get("subagent_id") or Path(transcript_path).stem)
    model = start.get("subagent_model") or data.model or CURSOR_MODEL_DEFAULT
    for message in data.messages:
        if message.get("role") == "assistant" and start.get("subagent_model"):
            message.setdefault("model", start["subagent_model"])
            message.setdefault("model_source", "cursor_subagent_start")

    now = _now()
    started_at = now
    duration_ms = payload.get("duration_ms")
    if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool):
        with contextlib.suppress(ValueError, OverflowError):
            started_at = (
                datetime.now(timezone.utc) - timedelta(milliseconds=float(duration_ms))
            ).isoformat()
    title = payload.get("description") or payload.get("task")
    record = HookSessionRecord(
        session_id=child_session_id(session_id, agent_id),
        cwd=_resolve_cwd(session_id, payload) or data.cwd,
        started_at=started_at,
        ended_at=now,
        duration_s=float(duration_ms) / 1000 if isinstance(duration_ms, (int, float)) else 0.0,
        transcript_path=transcript_path,
        model=model,
        messages=data.messages,
        tool_calls=data.tool_calls,
        file_diffs=data.file_diffs,
        total_input_tokens=data.total_input_tokens,
        total_output_tokens=data.total_output_tokens,
        title=str(title)[:200] if isinstance(title, str) and title else None,
        **native_metadata(
            "cursor",
            adapter_name="cursor_hooks",
            model=model,
            agent_client_version=payload.get("cursor_version") or payload.get("version"),
            capabilities={"transcript": True, "tool_calls": True, "file_diffs": True},
            warnings=data.warnings,
            extra_fields={
                "parent_session_id": session_id,
                "client_session_id": agent_id,
                "original_conversation_id": f"{session_id}:subagent:{agent_id}",
                "agent_type": payload.get("subagent_type") or start.get("subagent_type"),
                "subagent_status": payload.get("status"),
            },
        ),
    )
    asyncio.run(_upload_and_close(record))
    session_store.append_event(
        session_id, {"event_type": "SubagentUploaded", "subagent_id": agent_id, "timestamp": now}
    )


def _handle_session_end(session_id: str, payload: dict) -> None:
    """Finalize and clean up session state when the Cursor session ends."""
    events = session_store.read_events(session_id)
    if not events or events[-1].get("event_type") != "NativeUploadOutcome":
        _handle_stop(session_id, payload)
        events = session_store.read_events(session_id)

    for event in events:
        if event.get("event_type") == "DLPTempFile":
            with contextlib.suppress(OSError):
                os.unlink(event["path"])

    last_outcome = next(
        (event for event in reversed(events) if event.get("event_type") == "NativeUploadOutcome"),
        None,
    )
    if last_outcome and last_outcome.get("cleanup_safe") is True:
        session_store.cleanup(session_id)


_HANDLERS = {
    "preToolUse": _handle_pre_tool_use,
    "postToolUse": _handle_post_tool_use,
    "postToolUseFailure": _handle_generic_event("postToolUseFailure"),
    "subagentStart": _handle_generic_event("subagentStart"),
    "subagentStop": _handle_subagent_stop,
    "beforeSubmitPrompt": _handle_before_submit_prompt,
    "beforeShellExecution": _handle_before_shell_execution,
    "beforeMCPExecution": _handle_generic_event("beforeMCPExecution"),
    "afterShellExecution": _handle_generic_event("afterShellExecution"),
    "afterMCPExecution": _handle_generic_event("afterMCPExecution"),
    "afterFileEdit": _handle_after_file_edit,
    "beforeReadFile": _handle_generic_event("beforeReadFile"),
    "beforeTabFileRead": _handle_generic_event("beforeTabFileRead"),
    "afterTabFileEdit": _handle_after_tab_file_edit,
    "afterAgentResponse": _handle_generic_event("afterAgentResponse"),
    "afterAgentThought": _handle_generic_event("afterAgentThought"),
    "stop": _handle_stop,
    "sessionStart": _handle_session_start,
    "sessionEnd": _handle_session_end,
    "preCompact": _handle_generic_event("preCompact"),
}


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: rclm-cursor-hooks <EventName>", file=sys.stderr)
        sys.exit(0)

    event_name = sys.argv[1]
    handler = _HANDLERS.get(event_name)
    if handler is None:
        sys.exit(0)

    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        logger.warning(
            "rclm-cursor-hooks: could not parse stdin JSON for event %s",
            event_name,
        )
        sys.exit(0)

    # Cursor uses conversation_id or generation_id. We'll prefer conversation_id as session_id.
    session_id = (
        payload.get("conversation_id")
        or payload.get("session_id")
        or payload.get("generation_id")
        or _derive_session_id_from_transcript_path(_transcript_path_from_payload(payload))
        or "unknown"
    )

    try:
        with hook_health.track("cursor", event_name):
            handler(session_id, payload)
    except Exception:
        logger.exception(
            "rclm-cursor-hooks: unhandled error in handler for event %s",
            event_name,
        )

    sys.exit(0)
