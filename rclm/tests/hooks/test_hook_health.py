"""Tests for rclm.hooks.hook_health."""

import pytest

from rclm.hooks import hook_health


def _lines() -> list[str]:
    return hook_health._LOG_PATH.read_text().splitlines()


def test_track_records_ok_run():
    with hook_health.track("cursor", "preToolUse"):
        pass

    summary, claimed = hook_health.claim_summary()

    assert claimed is True
    assert summary["cursor"]["runs"] == 1
    assert summary["cursor"]["errors"] == 0
    assert summary["cursor"]["unfinished"] == 0
    assert summary["cursor"]["last_run_at"].endswith("Z")
    assert summary["cursor"]["last_error_at"] is None


def test_track_records_error_and_reraises():
    with pytest.raises(RuntimeError), hook_health.track("claude", "Stop"):
        raise RuntimeError("boom")

    summary, _ = hook_health.claim_summary()

    assert summary["claude"]["errors"] == 1
    assert summary["claude"]["last_error_event"] == "Stop"
    assert summary["claude"]["last_run_at"] is None


def test_old_start_without_end_counts_as_unfinished():
    hook_health._append("S\tcursor\tbeforeShellExecution\tabc\t1000.000\n")

    summary, _ = hook_health.claim_summary(now=1000.0 + 3600)

    assert summary["cursor"]["unfinished"] == 1
    assert summary["cursor"]["last_error_event"] == "beforeShellExecution"


def test_recent_start_without_end_is_deferred_not_counted():
    hook_health._append("S\tcursor\tstop\tabc\t1000.000\n")

    summary, _ = hook_health.claim_summary(now=1010.0)

    assert summary == {}
    # Written back so its end line can pair with it next time.
    assert _lines() == ["S\tcursor\tstop\tabc\t1000.000"]
    hook_health.release_claim()
    hook_health._append("E\tcursor\tstop\tabc\t1012.000\tok\n")

    summary, _ = hook_health.claim_summary(now=1020.0)

    assert summary["cursor"]["runs"] == 1
    assert summary["cursor"]["unfinished"] == 0


def test_unreleased_claim_is_resummarized_with_new_lines():
    with hook_health.track("codex", "Stop"):
        pass
    hook_health.claim_summary()  # upload "failed": claim not released
    with hook_health.track("codex", "Stop"):
        pass

    summary, _ = hook_health.claim_summary()

    assert summary["codex"]["runs"] == 2


def test_release_claim_drops_counted_runs():
    with hook_health.track("codex", "Stop"):
        pass
    hook_health.claim_summary()
    hook_health.release_claim()

    summary, claimed = hook_health.claim_summary()

    assert summary == {}
    assert claimed is False


def test_malformed_lines_are_ignored():
    hook_health._append("garbage\nS\tcursor\n\nE\tx\ty\tz\tnot-a-float\tok\n")
    with hook_health.track("cursor", "stop"):
        pass

    summary, _ = hook_health.claim_summary()

    assert summary["cursor"]["runs"] == 1


def test_log_path_env_override(monkeypatch, tmp_path):
    target = tmp_path / "custom" / "runs.log"
    monkeypatch.setenv("RCLM_HOOK_RUNS_LOG", str(target))
    assert hook_health._resolve_log_path() == target


def test_log_path_defaults_to_home(monkeypatch):
    monkeypatch.delenv("RCLM_HOOK_RUNS_LOG", raising=False)
    assert hook_health._resolve_log_path() == hook_health._DEFAULT_LOG_PATH
