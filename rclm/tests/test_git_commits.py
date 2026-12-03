import io
import json
import os
import subprocess
import time
from urllib.error import URLError

import pytest

from rclm import _config, git_worker
from rclm import git_commits as journal
from rclm._models import HookSessionRecord
from rclm._uploader import UploadStatus, upload
from rclm.hooks.git_capture import capture_tool

SCOPE = "test-capture"


@pytest.mark.asyncio
async def test_offline_session_recovers_and_links_commits_in_two_repositories(
    tmp_path, monkeypatch
):
    creds = _config.Credentials("https://test.invalid", "test-key")
    monkeypatch.setattr(_config, "load", lambda: {"dlp": False})
    monkeypatch.setattr(_config, "resolve_credentials", lambda cfg: creds)
    monkeypatch.setattr(git_worker._device, "device_id", lambda: "test-device")
    before = "setting = 'previous feature default'\n"
    after = "setting = 'new feature default'\n"
    roots = [repository(tmp_path / name) for name in ("server", "frontend")]
    for root in roots:
        path = root / "settings.py"
        path.write_text(before)
        commit(root, path.name)
        path.write_text(after)
        capture_tool(
            "provider-session",
            str(tmp_path),
            "Edit",
            {"file_path": str(path), "old_string": before, "new_string": after},
            {"success": True},
        )

    class OfflineSession:
        def post(self, *args, **kwargs):
            raise OSError("offline")

    record = HookSessionRecord(
        session_id="provider-session",
        cwd=str(tmp_path),
        started_at="2026-04-27T00:00:00Z",
        ended_at="2026-04-27T00:01:00Z",
        duration_s=60,
        transcript_path=None,
        model=None,
    )
    outcome = await upload(record, OfflineSession(), max_retries=1)
    assert outcome.status is UploadStatus.QUEUED

    oids = [commit(root, "settings.py") for root in roots]
    calls = []
    online = False

    class Response(io.BytesIO):
        status = 201

    class Opener:
        def open(self, request, timeout):
            if not online:
                raise URLError("offline")
            body = json.loads(request.data)
            calls.append(body)
            return Response(
                json.dumps({"session_id": body["session_id"], "blob_key": "saved"}).encode()
            )

    monkeypatch.setattr(git_worker, "build_opener", lambda *args: Opener())
    git_worker.run_once()
    assert calls == []
    online = True
    git_worker.run_once()
    git_worker.run_once()
    parent, *links = calls
    assert len(links) == 2
    assert {link["commit_oid"] for link in links} == set(oids)
    assert len({link["repository_id"] for link in links}) == 2
    assert {link["session_id"] for link in links} == {parent["session_id"]}


def git(root, *args, timestamp=None):
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    if timestamp:
        env.update(GIT_AUTHOR_DATE=f"{timestamp} +0000", GIT_COMMITTER_DATE=f"{timestamp} +0000")
    return subprocess.run(
        ["git", "-C", str(root), *args], env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


def repository(root):
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "Fixture")
    git(root, "config", "user.email", "fixture@example.test")
    git(root, "config", "core.hooksPath", str(root / "empty-hooks"))
    return root


def commit(root, *files, timestamp=None):
    git(root, "add", "--", *files)
    git(root, "commit", "-m", "change", timestamp=timestamp)
    return git(root, "rev-parse", "HEAD")


def edit(root, session, path, before, after, **kwargs):
    target = root / path
    text = target.read_text() if target.exists() else ""
    target.write_text(text.replace(before, after, 1) if before else text + after)
    journal.record_edit(session, str(root), path, before, after, SCOPE, **kwargs)


def test_amend_keeps_original_link_and_matches_surviving_edit(tmp_path):
    root = repository(tmp_path / "checkout")
    filename = "settings.py"
    before = "setting = 'previous feature default'\n"
    after = "setting = 'new feature default'\n"
    (root / filename).write_text(before)
    commit(root, filename)
    edit(root, "conversation", filename, before, after)
    journal.acknowledge("conversation", "canonical", SCOPE)
    original = commit(root, filename)
    items = []
    journal.run_pending(SCOPE, lambda item: items.append(item) or True)

    git(root, "commit", "--amend", "-m", "changed commit message")
    amended = git(root, "rev-parse", "HEAD")
    journal.run_pending(SCOPE, lambda item: items.append(item) or True)

    assert [item["commit_oid"] for item in items] == [original, amended]


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "_ROOT", tmp_path / "evidence")


def test_multiple_repos_root_commit_offline_canonical_and_replay(tmp_path):
    roots = [repository(tmp_path / s) for s in ("server", "client")]
    git(roots[0], "remote", "add", "origin", "https://hush:password@github.com/TEAM/SERVER.git")
    shas = []
    for root in roots:
        edit(root, "one", "same.txt", None, "unique configuration setting\n")
        shas.append(commit(root, "same.txt"))
    journal.run_pending(SCOPE, lambda _: pytest.fail("canonical id is pending"))
    journal.acknowledge("one", "canonical", SCOPE)
    journal.run_pending(SCOPE, lambda _: False)
    items = []
    journal.run_pending(SCOPE, lambda row: items.append(row) or True)
    journal.run_pending(SCOPE, lambda _: pytest.fail("duplicate delivery"))
    assert {r["commit_oid"] for r in items} == set(shas)
    assert {r["session_id"] for r in items} == {"canonical"}
    assert {r["repository_id"] for r in items if not r["repository_id"].startswith("local:")} == {
        "github.com/team/server"
    }


def test_partial_staging_two_sessions_and_worktree_identity(tmp_path):
    root = repository(tmp_path / "work")
    (root / "file").write_text("baseline request timeout\nseparator\nbaseline session config\n")
    commit(root, "file")
    other = tmp_path / "linked"
    git(root, "worktree", "add", "-b", "topic", str(other))
    edit(root, "a", "file", "baseline request timeout", "revised request timeout")
    git(root, "add", "file")
    edit(root, "b", "file", "baseline session config", "revised session config")
    git(root, "commit", "-m", "partially staged")
    a = git(root, "rev-parse", "HEAD")
    b = commit(root, "file")
    edit(other, "c", "file", "baseline session config", "worktree session config")
    c = commit(other, "file")
    for sid in "abc":
        journal.acknowledge(sid, sid, SCOPE)
    items = []
    journal.run_pending(SCOPE, lambda r: items.append(r) or True)
    assert {(r["session_id"], r["commit_oid"]) for r in items} == {("a", a), ("b", b), ("c", c)}
    assert len({r["repository_id"] for r in items}) == 1


def test_ambiguous_ignored_policy_discard_and_scope(tmp_path):
    root = repository(tmp_path / "work")
    edit(root, "a", "file", None, "exactly shared distinctive edit")
    journal.record_edit("b", str(root), "file", None, "exactly shared distinctive edit", SCOPE)
    commit(root, "file")
    for s in "ab":
        journal.acknowledge(s, s, SCOPE)
    journal.run_pending(SCOPE, lambda _: pytest.fail("ambiguous attribution"))
    edit(root, "partition", "new", None, "private projected revenue")
    commit(root, "new")
    journal.acknowledge("partition", "ok", SCOPE)
    journal.run_pending("different account", lambda _: pytest.fail("leak"))
    journal.run_pending(
        SCOPE,
        lambda _: pytest.fail("restricted path"),
        allowed_path=lambda p: not p.endswith("/new"),
    )
    assert not journal.has_edits("partition", SCOPE)
    journal.discard("a", SCOPE)
    assert not journal.has_edits("a", SCOPE)


def test_delayed_receipt_skips_older_commit_and_dedupes(tmp_path):
    root = repository(tmp_path / "work")
    start = int(time.time()) - 1000
    (root / "file").write_text("original feature settings\n")
    commit(root, "file", timestamp=start)
    (root / "file").write_text("changed feature settings\n")
    commit_id = commit(root, "file", timestamp=start + 200)
    for _ in range(2):
        journal.record_edit(
            "late",
            str(root),
            "file",
            "original feature settings",
            "changed feature settings",
            SCOPE,
            observed_at=start + 100.5,
        )
    journal.acknowledge("late", "canonical", SCOPE)
    items = []
    journal.run_pending(SCOPE, lambda r: items.append(r) or True)
    assert [r["commit_oid"] for r in items] == [commit_id]
    with journal._database(SCOPE) as db:
        assert db.execute("SELECT count(*) FROM edits").fetchone()[0] == 1
