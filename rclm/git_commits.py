"""Local, credential-scoped evidence for attributing committed edits to native sessions."""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

_ROOT = Path.home() / ".reclaimllm" / "git-evidence"
_TTL = 30 * 86400
_MAX_BYTES = 512 * 1024
_LOG_LIMIT = 2048
_LOG_BATCH = 24
_PATH_BATCH = 12
_UNBORN = "unborn"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS repositories(common_dir TEXT PRIMARY KEY, id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, canonical TEXT, discarded INTEGER DEFAULT 0, touched INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS edits(
 id INTEGER PRIMARY KEY, session TEXT REFERENCES sessions(id) ON DELETE CASCADE,
 root TEXT NOT NULL, repository TEXT NOT NULL, format TEXT NOT NULL, path TEXT NOT NULL,
 fragment TEXT NOT NULL, cursor TEXT NOT NULL, matched INTEGER DEFAULT 0, checked REAL DEFAULT 0,
 gap INTEGER DEFAULT 0, created INTEGER NOT NULL, receipt TEXT, invalidated INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS edit_paths ON edits(root,path,checked);
CREATE UNIQUE INDEX IF NOT EXISTS edit_receipts ON edits(session,root,path,receipt,fragment) WHERE receipt IS NOT NULL;
CREATE TABLE IF NOT EXISTS links(session TEXT REFERENCES sessions(id) ON DELETE CASCADE,
 repository TEXT, format TEXT, oid TEXT, delivered INTEGER DEFAULT 0,
 PRIMARY KEY(session,repository,format,oid));
CREATE TABLE IF NOT EXISTS link_sources(edit INTEGER REFERENCES edits(id) ON DELETE CASCADE,
 oid TEXT, PRIMARY KEY(edit,oid));
CREATE TABLE IF NOT EXISTS session_retries(
 session TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
 payload TEXT NOT NULL, queued REAL NOT NULL);
"""


def _db_path(scope):
    return _ROOT / (hashlib.sha256(scope.encode()).hexdigest() + ".sqlite3")


@contextlib.contextmanager
def _database(scope):
    _ROOT.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = _db_path(scope)
    conn = sqlite3.connect(path, timeout=3)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA)
        with conn:
            cutoff = int(time.time()) - _TTL
            conn.execute("DELETE FROM sessions WHERE touched < ?", (cutoff,))
            conn.execute("DELETE FROM edits WHERE created < ?", (cutoff,))
            conn.execute("DELETE FROM session_retries WHERE queued < ?", (cutoff,))
        yield conn
    finally:
        conn.close()


def _git(cwd, *args):
    """Limit time and memory, including when a repository has unusual diff attributes."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_TERMINAL_PROMPT="0",
        GIT_OPTIONAL_LOCKS="0",
        GIT_NO_LAZY_FETCH="1",
        GIT_ALLOW_PROTOCOL="",
        LC_ALL="C",
    )
    cmd = [
        "git",
        "--no-replace-objects",
        "--literal-pathspecs",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.bigFileThreshold=512k",
        "-C",
        str(cwd),
        *args,
    ]
    try:
        with tempfile.TemporaryFile() as output:
            result = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=4,
                env=env,
            )
            if result.returncode or output.tell() > _MAX_BYTES:
                return None
            output.seek(0)
            return output.read().decode("utf-8")
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None


def _remote_id(raw):
    if not raw:
        return None
    raw = raw.strip()
    if "://" not in raw:
        scp = re.fullmatch(r"(?:[\w.-]+@)?([\w.-]+):([\w./-]+)", raw)
        if not scp:
            return None
        raw = f"ssh://{scp[1]}/{scp[2]}"
    try:
        url = urlsplit(raw)
        host = url.hostname
        if url.scheme not in {"https", "http", "ssh", "git"} or url.port is not None:
            return None
    except ValueError:
        return None
    if host not in {"github.com", "gitlab.com", "bitbucket.org"}:
        return None
    parts = url.path.strip("/").removesuffix(".git").split("/")
    if len(parts) < 2 or any(
        p in {".", ".."} or not re.fullmatch(r"[\w.-]+", p, re.ASCII) for p in parts
    ):
        return None
    if host == "github.com":
        parts = [p.lower() for p in parts]
    name = "/".join([host, *parts])
    return name if len(name) <= 320 else None


def _discover(cwd, path):
    base = Path(cwd)
    if not base.is_absolute():
        return None
    target = base / path
    # Resolve the parent, including symlinked ancestors. A final symlink is a tree entry itself.
    target = target.parent.resolve() / target.name
    directory = target.parent
    while not directory.is_dir() and directory != directory.parent:
        directory = directory.parent
    info = _git(
        directory,
        "rev-parse",
        "--path-format=absolute",
        "--show-toplevel",
        "--git-common-dir",
        "--show-object-format",
    )
    if not info:
        return None
    fields = info.splitlines()
    if len(fields) != 3 or fields[2] not in {"sha1", "sha256"}:
        return None
    root, common_dir, fmt = fields
    relative = target.relative_to(Path(root).resolve())
    if ".git" in relative.parts or ".." in relative.parts:
        return None
    return root, common_dir, fmt, relative.as_posix()


def _lines_hash(lines):
    return [hashlib.sha256(s.encode()).hexdigest() for s in lines]


def _fragments(before, after):
    if any(x is not None and not isinstance(x, str) for x in (before, after)):
        return []
    if sum(len(x or "") for x in (before, after)) > _MAX_BYTES:
        return []
    old, new = (before or "").splitlines(), (after or "").splitlines()
    if max(len(old), len(new)) > 4096:
        return []
    fragments = []
    for tag, old_start, old_end, new_start, new_end in difflib.SequenceMatcher(
        None, old, new
    ).get_opcodes():
        if tag == "equal":
            continue
        removed, added = old[old_start:old_end], new[new_start:new_end]
        # Formatting, delimiters, and ubiquitous one-word edits have little identifying value.
        words = set(re.findall(r"[A-Za-z0-9_]+", " ".join(removed + added)))
        if sum(map(len, words)) < 12 or (len(words) < 2 and max(map(len, words), default=0) < 18):
            continue
        left = (
            old[old_start - 1 : old_start]
            if old_start and new_start and old[old_start - 1] == new[new_start - 1]
            else []
        )
        right = (
            old[old_end : old_end + 1]
            if old_end < len(old) and new_end < len(new) and old[old_end] == new[new_end]
            else []
        )
        fragments.append(
            json.dumps(
                [_lines_hash(x) for x in (removed, added, left, right)], separators=(",", ":")
            )
        )
    return fragments[:128]


def _reflog(root, limit):
    result = _git(
        root, "reflog", "show", f"-n{limit}", "--date=raw", "--format=%H%x09%gD%x09%gs", "HEAD"
    )
    if result is None:
        return None
    entries = []
    for line in result.splitlines():
        fields = line.split("\t", 2)
        if len(fields) != 3 or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", fields[0]):
            return None
        # The SHA, timestamp and reflog action survive insertion of newer reflog entries.
        clock = re.search(r"@\{(\d+) [+-]\d+\}$", fields[1])
        if not clock:
            return None
        entries.append(
            (hashlib.sha256(line.encode()).hexdigest(), fields[0], fields[2], int(clock[1]))
        )
    return entries


def _touch(conn, session_id):
    conn.execute(
        "INSERT INTO sessions(id,touched) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET touched=excluded.touched",
        (session_id, int(time.time())),
    )


def record_edit(session_id, cwd, path, old_text, new_text, scope, *, observed_at=None):
    """Record a successful text edit before its resulting commit. Unknown edits are skipped."""
    fragments = _fragments(old_text, new_text)
    if not fragments or not all((scope, session_id, cwd, path)):
        return
    try:
        checkout = _discover(cwd, path)
        if not checkout:
            return
        root, common_dir, fmt, relative = checkout
        log = _reflog(root, 1)
        if not log and _git(root, "rev-parse", "--verify", "HEAD") is not None:
            return  # Existing history with unavailable reflog cannot provide a safe baseline.
        cursor = log[0][0] if log else _UNBORN
        receipt = None
        if observed_at is not None:
            if (
                not math.isfinite(observed_at)
                or not time.time() - _TTL <= observed_at <= time.time() + 1
            ):
                return
            receipt = repr(observed_at)
            if log and log[0][3] > observed_at:
                history = _reflog(root, _LOG_LIMIT)
                if history is None:
                    return
                earlier = next((entry for entry in history if entry[3] <= observed_at), None)
                if earlier is None and len(history) == _LOG_LIMIT:
                    return
                cursor = earlier[0] if earlier else _UNBORN
        with _database(scope) as conn, conn:
            _touch(conn, session_id)
            if conn.execute("SELECT discarded FROM sessions WHERE id=?", (session_id,)).fetchone()[
                0
            ]:
                return
            repo = conn.execute(
                "SELECT id FROM repositories WHERE common_dir=?", (common_dir,)
            ).fetchone()
            if repo:
                repo_id = repo[0]
            else:
                origins = (
                    _git(root, "config", "--get-all", "remote.origin.url") or ""
                ).splitlines()
                repo_id = (
                    _remote_id(origins[0]) if len(origins) == 1 else None
                ) or f"local:{uuid.uuid4()}"
                conn.execute("INSERT INTO repositories VALUES(?,?)", (common_dir, repo_id))
            conn.executemany(
                "INSERT OR IGNORE INTO edits(session,root,repository,format,path,fragment,cursor,created,receipt) VALUES(?,?,?,?,?,?,?,?,?)",
                [
                    (session_id, root, repo_id, fmt, relative, f, cursor, int(time.time()), receipt)
                    for f in fragments
                ],
            )
    except (OSError, ValueError, sqlite3.Error):
        return


def acknowledge(session_id, canonical_id, scope):
    if not all((scope, session_id, canonical_id)) or not _db_path(scope).is_file():
        return
    with _database(scope) as conn, conn:
        conn.execute(
            "UPDATE sessions SET canonical=?,touched=? WHERE id=? AND discarded=0",
            (canonical_id, int(time.time()), session_id),
        )


def has_edits(session_id, scope):
    if not scope or not _db_path(scope).is_file():
        return False
    with _database(scope) as conn:
        return (
            conn.execute("SELECT 1 FROM edits WHERE session=? LIMIT 1", (session_id,)).fetchone()
            is not None
        )


def queue_session_retry(session_id, scope, payload):
    if not _db_path(scope).is_file():
        return False
    with _database(scope) as conn, conn:
        result = conn.execute(
            """INSERT INTO session_retries(session,payload,queued)
            SELECT id,?,? FROM sessions WHERE id=? AND discarded=0
            ON CONFLICT(session) DO UPDATE SET payload=excluded.payload,queued=excluded.queued""",
            (payload, time.time(), session_id),
        )
        return result.rowcount == 1


def session_retries(scope):
    if not _db_path(scope).is_file():
        return []
    with _database(scope) as conn:
        return conn.execute(
            "SELECT session,payload,queued FROM session_retries ORDER BY queued LIMIT 8"
        ).fetchall()


def clear_session_retry(session_id, scope, *, queued_before):
    if _db_path(scope).is_file():
        with _database(scope) as conn, conn:
            conn.execute(
                "DELETE FROM session_retries WHERE session=? AND queued<=?",
                (session_id, queued_before),
            )


def discard(session_id, scope):
    if not scope or not session_id or not _db_path(scope).is_file():
        return
    with _database(scope) as conn, conn:
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        conn.execute(
            "INSERT INTO sessions(id,discarded,touched) VALUES(?,1,?)",
            (session_id, int(time.time())),
        )


def _diff_blocks(diff):
    """Return the old and new line hashes for each contiguous change, with immediate context."""
    blocks = []
    removed, added, left = [], [], []
    in_hunk = False

    def flush(right):
        if removed or added:
            blocks.append(
                (_lines_hash(removed), _lines_hash(added), _lines_hash(left), _lines_hash(right))
            )
            removed.clear()
            added.clear()

    for line in diff.split("\n"):
        if line.startswith("@@ "):
            flush([])
            in_hunk = True
            left = []
        elif in_hunk and line.startswith("-"):
            removed.append(line[1:])
        elif in_hunk and line.startswith("+"):
            added.append(line[1:])
        elif in_hunk and line.startswith(" "):
            flush([line[1:]])
            left = [line[1:]]
    flush([])
    return blocks


def _positions(part, whole):
    if not part:
        return [0]
    return [
        i for i, first in enumerate(whole) if first == part[0] and whole[i : i + len(part)] == part
    ]


def _matches(fragment, blocks):
    old, new, left, right = fragment
    count = 0
    for removed, added, prev, following in blocks:
        old_pos, new_pos = _positions(old, removed), _positions(new, added)
        if not old_pos or not new_pos:
            continue
        # Require each supplied boundary on a side that carries actual edit content.
        for part, whole, positions in ((old, removed, old_pos), (new, added, new_pos)):
            if part:
                positions[:] = [
                    p
                    for p in positions
                    if (not left or (whole[p - 1 : p] if p else prev) == left)
                    and (
                        not right
                        or (whole[p + len(part) : p + len(part) + 1] or following) == right
                    )
                ]
        count += len(old_pos) * len(new_pos)
    return count == 1


def _inspect_path(conn, root, path, log):
    rows = conn.execute(
        "SELECT * FROM edits WHERE root=? AND path=? AND invalidated=0", (root, path)
    ).fetchall()
    positions = {mark: i for i, (mark, *_) in enumerate(log)}
    positions[_UNBORN] = len(log)
    by_cursor = defaultdict(list)
    for row in rows:
        i = positions.get(row["cursor"])
        if i is None or (row["cursor"] == _UNBORN and len(log) == _LOG_LIMIT):
            if log and len(log) == _LOG_LIMIT:
                conn.execute("UPDATE edits SET invalidated=1,gap=1 WHERE id=?", (row["id"],))
            continue
        by_cursor[i].append(row)
    oldest = max(by_cursor, default=0)
    active = []
    consumed = set()
    for i in range(oldest, max(0, oldest - _LOG_BATCH), -1):
        active.extend(by_cursor[i])
        mark, oid, action, _ = log[i - 1]
        if action.startswith(("checkout:", "reset:", "clone:")):
            conn.executemany(
                "UPDATE edits SET invalidated=1 WHERE id=?", [(r["id"],) for r in active]
            )
            active = []
        plain = action.startswith(("commit:", "commit (initial):"))
        rewritten = action.startswith(
            (
                "commit (amend):",
                "rebase (pick):",
                "rebase (continue):",
                "rebase (squash):",
                "rebase (fixup):",
            )
        )
        if plain or rewritten:
            diff = _git(
                root,
                "show",
                "--root",
                "--format=",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--diff-merges=off",
                "--unified=3",
                oid,
                "--",
                path,
            )
            if diff is None:
                conn.executemany("UPDATE edits SET gap=1 WHERE id=?", [(r["id"],) for r in active])
            else:
                blocks = _diff_blocks(diff)
                matches = defaultdict(list)
                for row in active:
                    if _matches(json.loads(row["fragment"]), blocks):
                        # Different context can describe the same change. Count competitors
                        # before filtering evidence consumed by an earlier ordinary commit.
                        fingerprint = tuple(tuple(s) for s in json.loads(row["fragment"])[:2])
                        matches[fingerprint].append(row)
                for candidates in matches.values():
                    if len({r["session"] for r in candidates}) != 1:
                        continue
                    for row in candidates:
                        if plain and (row["matched"] or row["id"] in consumed):
                            continue
                        conn.execute(
                            "INSERT OR IGNORE INTO links(session,repository,format,oid) VALUES(?,?,?,?)",
                            (row["session"], row["repository"], row["format"], oid),
                        )
                        conn.execute(
                            "INSERT OR IGNORE INTO link_sources VALUES(?,?)", (row["id"], oid)
                        )
                        conn.execute("UPDATE edits SET matched=1 WHERE id=?", (row["id"],))
                        consumed.add(row["id"])
        conn.executemany("UPDATE edits SET cursor=? WHERE id=?", [(mark, r["id"]) for r in active])


def run_pending(scope, send, *, allowed_path=None):
    """Scan a bounded group of paths and deliver acknowledged links with at-least-once retries."""
    if not scope or not _db_path(scope).is_file():
        return
    with _database(scope) as conn:
        groups = conn.execute(
            "SELECT root,path FROM edits WHERE invalidated=0 GROUP BY root,path ORDER BY min(checked),root,path LIMIT ?",
            (_PATH_BATCH,),
        ).fetchall()
        logs = {}
        for root, path in groups:
            if allowed_path and not allowed_path(str(Path(root) / path)):
                with conn:
                    conn.execute("DELETE FROM edits WHERE root=? AND path=?", (root, path))
                continue
            if root not in logs:
                logs[root] = _reflog(root, _LOG_LIMIT)
            with conn:
                # Serialize concurrent workers before reading evidence or moving its cursor.
                conn.execute(
                    "UPDATE edits SET checked=? WHERE root=? AND path=?", (time.time(), root, path)
                )
                if logs[root]:
                    _inspect_path(conn, root, path, logs[root])
        pending = conn.execute("""SELECT links.*,sessions.canonical FROM links JOIN sessions ON sessions.id=links.session
            WHERE delivered=0 AND canonical IS NOT NULL ORDER BY links.rowid LIMIT 64""").fetchall()
        for row in pending:
            sources = conn.execute(
                """SELECT root,path FROM link_sources JOIN edits ON edits.id=link_sources.edit
                WHERE edits.session=? AND repository=? AND format=? AND oid=?""",
                (row["session"], row["repository"], row["format"], row["oid"]),
            ).fetchall()
            if not sources or (
                allowed_path
                and not any(allowed_path(str(Path(s["root"]) / s["path"])) for s in sources)
            ):
                with conn:
                    conn.execute(
                        "DELETE FROM links WHERE session=? AND repository=? AND format=? AND oid=?",
                        (row["session"], row["repository"], row["format"], row["oid"]),
                    )
                continue
            observation = {
                "session_id": row["canonical"],
                "repository_id": row["repository"],
                "object_format": row["format"],
                "commit_oid": row["oid"],
                "evidence_type": "matched_edit",
                "rule_version": 1,
            }
            if send(observation):
                with conn:
                    conn.execute(
                        "UPDATE links SET delivered=1 WHERE session=? AND repository=? AND format=? AND oid=?",
                        (row["session"], row["repository"], row["format"], row["oid"]),
                    )
