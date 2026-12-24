"""Unit tests for the native Read result cap."""

from __future__ import annotations

from pathlib import Path

from rclm.hooks import context_memory, read_cache, read_result_cap, session_store
from rclm.hooks._analytics import estimate_tokens
from rclm.hooks.recallable_artifacts import ArtifactLimits, RecallableArtifactStore


def _wide_lines(start: int, end: int, *, width: int = 80, numbered: bool = False) -> str:
    rows = []
    for line in range(start, end + 1):
        body = f"line-{line}-" + ("x" * width)
        rows.append(f"{line}\t{body}\n" if numbered else f"{body}\n")
    return "".join(rows)


def _request(tmp_path: Path, name: str, content: str, **tool_input) -> read_cache.ReadRequest:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    request = read_cache.native_read_request(
        {"file_path": str(path), **tool_input}, cwd=str(tmp_path)
    )
    assert request is not None
    return request


def _settings(**overrides) -> read_result_cap.CapSettings:
    values = {"tokens": 4000, "head_ratio": 0.7, "min_saved_tokens": 500}
    values.update(overrides)
    return read_result_cap.CapSettings(**values)


def test_read_under_cap_stays_unchanged(tmp_path: Path) -> None:
    content = _wide_lines(1, 20, width=20)
    request = _request(tmp_path, "small.py", content)
    assert estimate_tokens(content) <= 4000

    application = read_result_cap.apply_read_cap(
        tool_name="Read",
        tool_response=content,
        effective_text=content,
        request=request,
        settings=_settings(),
        session_id="sid",
        tool_input={"file_path": request.path},
        tool_use_id="tool-1",
        turn=1,
        shadow=False,
        store_result=lambda *args, **kwargs: None,
    )

    assert application is None


def test_large_read_keeps_head_tail_marker_and_stub(tmp_path: Path, monkeypatch) -> None:
    content = _wide_lines(1, 250)
    request = _request(tmp_path, "large.py", content)
    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions")

    application = read_result_cap.apply_read_cap(
        tool_name="Read",
        tool_response=content,
        effective_text=content,
        request=request,
        settings=_settings(),
        session_id="sid-cap",
        tool_input={"file_path": request.path},
        tool_use_id="tool-1",
        turn=1,
        shadow=False,
        store_result=context_memory.store_result,
    )

    assert application is not None
    assert application.replacement is not None
    capped = application.replacement
    assert content.splitlines()[0] in capped
    assert content.splitlines()[-1] in capped
    assert "omitted by read cap" in capped
    assert "rclm://artifact/sha256/" in capped
    assert application.omitted_start_line is not None
    assert application.omitted_end_line is not None
    omitted = content.splitlines()[application.omitted_start_line - 1]
    assert omitted not in capped


def test_capped_text_saves_at_least_the_minimum(tmp_path: Path, monkeypatch) -> None:
    content = _wide_lines(1, 250)
    request = _request(tmp_path, "large.py", content)
    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions")

    application = read_result_cap.apply_read_cap(
        tool_name="Read",
        tool_response=content,
        effective_text=content,
        request=request,
        settings=_settings(),
        session_id="sid-save",
        tool_input={"file_path": request.path},
        tool_use_id="tool-1",
        turn=1,
        shadow=False,
        store_result=context_memory.store_result,
    )

    assert application is not None and application.replacement is not None
    saved = estimate_tokens(content) - estimate_tokens(application.replacement)
    assert saved >= 500
    assert len(application.replacement) < len(content)


def test_line_number_prefixes_stay_on_kept_lines(tmp_path: Path, monkeypatch) -> None:
    content = _wide_lines(1, 250, numbered=True)
    request = _request(tmp_path, "numbered.py", content)
    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions")

    application = read_result_cap.apply_read_cap(
        tool_name="Read",
        tool_response=content,
        effective_text=content,
        request=request,
        settings=_settings(),
        session_id="sid-num",
        tool_input={"file_path": request.path},
        tool_use_id="tool-1",
        turn=1,
        shadow=False,
        store_result=context_memory.store_result,
    )

    assert application is not None and application.replacement is not None
    assert application.replacement.startswith("1\tline-1-")
    last = content.splitlines()[-1]
    assert last in application.replacement
    assert last.startswith("250\t")


def test_marker_uses_real_file_lines_for_offset_reads(tmp_path: Path, monkeypatch) -> None:
    full = _wide_lines(1, 400)
    window = _wide_lines(101, 350)
    path = tmp_path / "offset.py"
    path.write_text(full, encoding="utf-8")
    request = read_cache.native_read_request(
        {"file_path": str(path), "offset": 100, "limit": 250},
        cwd=str(tmp_path),
    )
    assert request is not None
    assert request.start_line == 101
    monkeypatch.setattr(session_store, "_SESSIONS_DIR", tmp_path / "sessions")

    application = read_result_cap.apply_read_cap(
        tool_name="Read",
        tool_response=window,
        effective_text=window,
        request=request,
        settings=_settings(),
        session_id="sid-offset",
        tool_input={"file_path": str(path), "offset": 100, "limit": 250},
        tool_use_id="tool-1",
        turn=1,
        shadow=False,
        store_result=context_memory.store_result,
    )

    assert application is not None and application.replacement is not None
    start = application.omitted_start_line
    end = application.omitted_end_line
    assert start is not None and end is not None
    assert start >= 101
    assert f"Lines {start}-{end} of offset.py omitted by read cap" in application.replacement
    assert f"offset {start - 1} and limit {end - start + 1}" in application.replacement


def test_existing_artifact_handle_skips_the_cap(tmp_path: Path) -> None:
    content = _wide_lines(1, 250) + "rclm://artifact/sha256/" + ("a" * 64) + "\n"
    request = _request(tmp_path, "handled.py", content)

    application = read_result_cap.apply_read_cap(
        tool_name="Read",
        tool_response=content,
        effective_text=content,
        request=request,
        settings=_settings(),
        session_id="sid",
        tool_input={"file_path": request.path},
        tool_use_id="tool-1",
        turn=1,
        shadow=False,
        store_result=lambda *args, **kwargs: None,
    )

    assert application is None


def test_store_failure_returns_no_replacement(tmp_path: Path) -> None:
    content = _wide_lines(1, 250)
    request = _request(tmp_path, "large.py", content)

    application = read_result_cap.apply_read_cap(
        tool_name="Read",
        tool_response=content,
        effective_text=content,
        request=request,
        settings=_settings(),
        session_id="sid",
        tool_input={"file_path": request.path},
        tool_use_id="tool-1",
        turn=1,
        shadow=False,
        store_result=lambda *args, **kwargs: None,
    )

    assert application is None


def test_artifact_over_max_bytes_returns_no_replacement(tmp_path: Path, monkeypatch) -> None:
    content = _wide_lines(1, 250)
    request = _request(tmp_path, "large.py", content)
    store = RecallableArtifactStore(
        tmp_path / "artifacts",
        limits=ArtifactLimits(max_artifact_bytes=32),
    )
    monkeypatch.setattr(context_memory, "_artifacts", lambda: store)

    application = read_result_cap.apply_read_cap(
        tool_name="Read",
        tool_response=content,
        effective_text=content,
        request=request,
        settings=_settings(),
        session_id="sid",
        tool_input={"file_path": request.path},
        tool_use_id="tool-1",
        turn=1,
        shadow=False,
        store_result=context_memory.store_result,
    )

    assert application is None
