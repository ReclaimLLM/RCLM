import pytest

from rclm.hooks import hook_health


@pytest.fixture(autouse=True)
def _isolate_git_observer(tmp_path, monkeypatch):
    from rclm import git_commits, git_worker

    monkeypatch.setattr(git_commits, "_ROOT", tmp_path / "git-evidence")
    monkeypatch.setattr(git_worker, "provision", lambda **kwargs: None)


@pytest.fixture(autouse=True)
def _isolate_hook_health_log(tmp_path, monkeypatch):
    """Handler main() calls record hook runs; keep them out of the real home dir."""
    monkeypatch.setattr(hook_health, "_LOG_PATH", tmp_path / "hook_runs.log")
