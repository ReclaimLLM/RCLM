import shutil
import sys

import pytest

from rclm import _config, cli, lookup


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    if not shutil.which("rg"):
        pytest.skip("ripgrep is required")
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    (root / ".gitignore").write_text("ignored/\n")
    (root / "src").mkdir()
    (root / "ignored").mkdir()
    (root / "src" / "some file.py").write_text("before\nneedle\nafter\n")
    (root / "ignored" / "hidden.py").write_text("needle\n")
    (root / ".hidden.py").write_text("needle\n")
    (root / "prod.env").write_text("needle\n")
    (tmp_path / "outside.py").write_text("needle\n")
    (root / "escape.py").symlink_to(tmp_path / "outside.py")
    monkeypatch.chdir(root / "src")
    monkeypatch.setattr(_config, "load", lambda: {"dlp": True})
    return root


def test_cli_lookup_from_subdirectory(checkout, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rclm", "lookup", "excerpt", "needle", "--scope", "src"])
    cli.main()
    assert capsys.readouterr().out == "src/some file.py\n1: before\n2: needle\n3: after\n"
    assert lookup.run_lookup("files", query="*.py") == (0, "src/some file.py\n")
    assert lookup.run_lookup("matches", query="needle") == (0, "src/some file.py\n")


def test_ignored_and_protected_paths(checkout):
    assert lookup.run_lookup("matches", query="needle", scope="ignored")[0] == 1
    assert lookup.run_lookup("excerpt", file="ignored/hidden.py", start=1, end=1)[0] == 1
    for path in ("prod.env", "escape.py", "../outside.py"):
        assert lookup.run_lookup("excerpt", file=path, start=1, end=1)[0] == 2


def test_workspace_without_git_metadata_uses_current_directory(checkout, monkeypatch):
    (checkout / ".git").rmdir()
    monkeypatch.chdir(checkout)
    assert lookup.run_lookup("files", query="*.py") == (0, "src/some file.py\n")


def test_literal_ambiguity_and_arg_separator(checkout):
    source = checkout / "src" / "--option.py"
    source.write_text("-literal\n-literal\n")
    assert lookup.run_lookup("matches", query="-literal") == (0, "src/--option.py\n")
    status, text = lookup.run_lookup("excerpt", query="-literal")
    assert status == 3
    assert text.startswith("src/--option.py:1\nsrc/--option.py:2\n")
    assert lookup.run_lookup("excerpt", file="src/--option.py", start=2, end=2) == (
        0,
        "src/--option.py\n2: -literal\n",
    )


def test_dlp_runs_before_numbered_output(checkout, monkeypatch):
    fake_secret = "example-fake-secret-8992"
    (checkout / ".env").write_text(f"DEMO_API_KEY={fake_secret}\n")
    (checkout / "src" / "sample.py").write_text(f"constant = '{fake_secret}'\n")
    status, text = lookup.run_lookup("excerpt", query="constant")
    assert status == 0
    assert fake_secret not in text
    assert text == "src/sample.py\n1: constant = '[REDACTED:DEMO_API_KEY]'\n"

    def broken_scan(_cwd):
        raise lookup.dlp.DLPRedactionError(fake_secret)

    monkeypatch.setattr(lookup.dlp, "_load_secrets", broken_scan)
    status, text = lookup.run_lookup("excerpt", query="constant")
    assert status == 2
    assert fake_secret not in text


def test_output_cap_and_missing_ripgrep(checkout, monkeypatch):
    (checkout / "src" / "long.py").write_text("x" * 9000 + "\n")
    status, output = lookup.run_lookup("excerpt", file="src/long.py", start=1, end=1)
    assert status == 3
    assert len(output.encode()) <= lookup.MAX_OUTPUT_BYTES
    assert "Output limit reached" in output
    monkeypatch.setenv("PATH", str(checkout))
    assert lookup.run_lookup("files", query="*.py") == (
        2,
        "Install ripgrep (rg) and make it available on PATH.\n",
    )
