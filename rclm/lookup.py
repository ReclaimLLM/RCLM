"""Bounded repository lookups through the agent's native shell tool."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import stat
import time
from collections.abc import Callable
from contextlib import suppress
from itertools import islice
from pathlib import Path

from rclm import _config
from rclm.hooks import dlp
from rclm.hooks._project_key import _git_root

MAX_PATHS = 20
MAX_LINES = 40
MAX_OUTPUT_BYTES = 8 * 1024
_MAX_FILE_BYTES = 2 * 1024 * 1024
_SEARCH_SECONDS = 5
_COMPLETE, _NO_MATCH, _ERROR, _INCOMPLETE = range(4)
_RG_OPTIONS = (
    "--no-config",
    "--no-require-git",
    "--no-follow",
    "--null",
    "--color=never",
    "--glob",
    "!.env",
    "--glob",
    "!.env.*",
    "--glob",
    "!*.env",
    "--glob",
    "!.envrc",
)
_CONTROL_ESCAPES = {code: f"\\x{code:02x}" for code in (*range(32), 127) if code != 9}


class LookupError(Exception):
    """A lookup error safe to return through the shell."""


def _visible_path(path: Path) -> bool:
    return not any(part.startswith(".") or dlp._is_env_file(part) for part in path.parts)


def _relative_path(root: Path, value: str, *, directory: bool) -> Path:
    path = Path(value)
    if path.anchor or ".." in path.parts or not _visible_path(path):
        raise LookupError("Choose a visible, unprotected path relative to the checkout root.")
    full_path = root / path
    try:
        if full_path.resolve(strict=True) != full_path:
            raise LookupError("Symbolic links are outside the lookup scope.")
        mode = full_path.stat().st_mode
    except (OSError, ValueError, RuntimeError) as exc:
        raise LookupError("The lookup path is unavailable.") from exc
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise LookupError("Choose a directory for --scope or a regular file for --file.")
    return path


async def _collect_paths(
    process: asyncio.subprocess.Process, accept: Callable[[Path], bool], limit: int
) -> list[Path]:
    assert process.stdout is not None
    paths: list[Path] = []
    pending = b""
    while chunk := await process.stdout.read(4096):
        *records, pending = (pending + chunk).split(b"\0")
        if len(pending) > MAX_OUTPUT_BYTES:
            raise LookupError("ripgrep returned an oversized path. Narrow the lookup scope.")
        for record in records:
            if not record:
                continue
            path = Path(os.fsdecode(record))
            if not path.anchor and _visible_path(path) and accept(path):
                paths.append(path)
                if len(paths) >= limit:
                    return paths
    if await process.wait() not in (0, 1):
        raise LookupError("ripgrep could not complete the search. Check the scope and permissions.")
    return paths


async def _rg_paths(
    root: Path,
    arguments: tuple[str, ...],
    accept: Callable[[Path], bool],
    limit: int,
    deadline: float,
) -> list[Path]:
    try:
        process = await asyncio.create_subprocess_exec(
            "rg",
            *_RG_OPTIONS,
            *arguments,
            cwd=root,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except FileNotFoundError as exc:
        raise LookupError("Install ripgrep (rg) and make it available on PATH.") from exc
    except OSError as exc:
        raise LookupError("Could not run ripgrep.") from exc
    try:
        return await asyncio.wait_for(
            _collect_paths(process, accept, limit), max(0, deadline - time.monotonic())
        )
    except asyncio.TimeoutError as exc:
        raise LookupError("The search timed out. Narrow the lookup scope.") from exc
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        await process.communicate()


def _read_source(root: Path, path: Path) -> str:
    full_path = root / _relative_path(root, str(path), directory=False)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(full_path, flags), "rb") as file:
            opened = os.fstat(file.fileno())
            if (
                not stat.S_ISREG(opened.st_mode)
                or full_path.resolve(strict=True) != full_path
                or not os.path.samestat(opened, full_path.lstat())
            ):
                raise LookupError("The selected file changed during lookup. Retry the lookup.")
            if opened.st_size > _MAX_FILE_BYTES:
                raise LookupError("The selected file exceeds the 2 MiB excerpt limit.")
            data = file.read(_MAX_FILE_BYTES + 1)
    except (OSError, RuntimeError) as exc:
        raise LookupError("The selected file could not be read.") from exc
    if len(data) > _MAX_FILE_BYTES:
        raise LookupError("The selected file exceeds the 2 MiB excerpt limit.")
    if b"\0" in data:
        raise LookupError("Excerpts are available for UTF-8 text files.")
    try:
        return data.decode("utf-8").replace("\r\n", "\n")
    except UnicodeError as exc:
        raise LookupError("Excerpts are available for UTF-8 text files.") from exc


def _display_path(path: Path, redact: Callable[[str], str]) -> str:
    return json.dumps(redact(path.as_posix()), ensure_ascii=False)[1:-1]


async def _lookup(
    root: Path,
    mode: str,
    query: str | None,
    scope: str,
    file: str | None,
    start: int | None,
    end: int | None,
    redact: Callable[[str], str],
) -> tuple[int, list[str]]:
    deadline = time.monotonic() + _SEARCH_SECONDS
    visible_files = ("--files", "--", ".")
    if file is not None:
        if query is not None or scope != "." or start is None or end is None:
            raise LookupError("Use --file with --start and --end, or a literal with --scope.")
        if not 1 <= start <= end or end - start + 1 > MAX_LINES:
            raise LookupError(f"Choose a positive, inclusive range of up to {MAX_LINES} lines.")
        path = _relative_path(root, file, directory=False)
        paths = await _rg_paths(root, visible_files, lambda item: item == path, 1, deadline)
    else:
        if not query or any(ch in query for ch in ("\n", "\r", "\0")):
            raise LookupError("Provide a nonempty filename glob or single-line literal.")
        if start is not None or end is not None:
            raise LookupError("--start and --end require --file.")
        scope_path = _relative_path(root, scope, directory=True)

        if mode == "files":
            paths = await _rg_paths(
                root,
                visible_files,
                lambda item: (
                    item.is_relative_to(scope_path) and fnmatch.fnmatchcase(item.name, query)
                ),
                MAX_PATHS + 1,
                deadline,
            )
        else:
            # An ignored directory given as an explicit ripgrep argument can be searched.
            if scope_path.parts and not await _rg_paths(
                root, visible_files, lambda item: item.is_relative_to(scope_path), 1, deadline
            ):
                return _NO_MATCH, ["No matching files."]
            arguments = (
                "--files-with-matches",
                "--fixed-strings",
                "--",
                query,
                f".{os.sep}{scope_path}",
            )
            paths = await _rg_paths(root, arguments, lambda _path: True, MAX_PATHS + 1, deadline)

    if not paths:
        return _NO_MATCH, ["No matching files."]
    if mode == "excerpt" and len(paths) == 1:
        return _excerpt(root, paths[0], query, start, end, redact)

    lines = [_display_path(path, redact) for path in sorted(paths[:MAX_PATHS])]
    if len(paths) > MAX_PATHS or mode == "excerpt":
        lines.append(
            "More than one candidate. Narrow the lookup scope or select a file."
            if mode == "excerpt"
            else "More paths matched. Narrow the lookup scope or glob."
        )
        return _INCOMPLETE, lines
    return _COMPLETE, lines


def _excerpt(
    root: Path,
    path: Path,
    literal: str | None,
    start: int | None,
    end: int | None,
    redact: Callable[[str], str],
) -> tuple[int, list[str]]:
    source = _read_source(root, path)
    original_lines = source.removesuffix("\n").split("\n") if source else []
    if literal is not None:
        locations = list(
            islice(
                (n for n, line in enumerate(original_lines, 1) if literal in line), MAX_PATHS + 1
            )
        )
        if not locations:
            raise LookupError("The match changed during lookup. Retry the lookup.")
        if len(locations) > 1:
            display_path = _display_path(path, redact)
            lines = [f"{display_path}:{n}" for n in locations[:MAX_PATHS]]
            lines.append("Multiple matches. Select a line range with --file, --start, and --end.")
            return _INCOMPLETE, lines
        start, end = max(1, locations[0] - 10), min(len(original_lines), locations[0] + 10)
    assert start is not None and end is not None
    if start > len(original_lines):
        return _NO_MATCH, ["The requested range starts after the end of the file."]
    end = min(end, len(original_lines))

    lines = redact(source).split("\n")
    return _COMPLETE, [
        _display_path(path, redact),
        *(f"{n}: {lines[n - 1].translate(_CONTROL_ESCAPES)}" for n in range(start, end + 1)),
    ]


def _output(status: int, rendered: str) -> tuple[int, str]:
    escaped = rendered.encode("utf-8", errors="backslashreplace")
    if len(escaped) <= MAX_OUTPUT_BYTES:
        return status, escaped.decode("utf-8")
    marker = b"Output limit reached. Narrow the lookup or request a smaller line range.\n"
    prefix = escaped[: MAX_OUTPUT_BYTES - len(marker)]
    return _INCOMPLETE, (prefix[: prefix.rfind(b"\n") + 1] + marker).decode("utf-8")


def run_lookup(
    mode: str,
    *,
    query: str | None = None,
    scope: str = ".",
    file: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> tuple[int, str]:
    """Run one bounded lookup and return its status and safe, printable output."""
    try:
        root = _git_root(str(Path.cwd()))
        cfg = _config.load()
        dlp_enabled = _config.dlp_enabled(cfg if isinstance(cfg, dict) else {})
        scrub_set = None

        def redact(value: str) -> str:
            nonlocal scrub_set
            if not dlp_enabled:
                return value
            if scrub_set is None:
                # Redact before numbering and preserve offsets for multiline secrets.
                scrub_set = [
                    (secret, replacement + "\n" * secret.count("\n"))
                    for secret, replacement in dlp._build_scrub_set(dlp._load_secrets(str(root)))
                ]
            return dlp._scrub(value, scrub_set)

        status, lines = asyncio.run(_lookup(root, mode, query, scope, file, start, end, redact))
        return _output(status, "\n".join(lines) + "\n")
    except LookupError as exc:
        return _ERROR, f"{exc}\n"
    except dlp.DLPRedactionError:
        return _ERROR, "Lookup output was withheld because DLP could not validate it.\n"
