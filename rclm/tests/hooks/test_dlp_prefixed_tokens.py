"""Upload-time redaction of self-identifying tokens the agent wrote (not from .env)."""

import json

import pytest

from rclm.hooks import dlp

GH = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


def _redact(value: object, tmp_path) -> object:
    return json.loads(dlp.redact_json_payload(json.dumps(value), str(tmp_path)))


@pytest.mark.parametrize(
    ("raw", "placeholder"),
    [
        (GH, "[REDACTED:GITHUB_TOKEN]"),
        ("github_pat_" + "A" * 30, "[REDACTED:GITHUB_TOKEN]"),
        ("AKIA" + "ABCDEFGHIJKLMNOP", "[REDACTED:AWS_ACCESS_KEY]"),
        ("glpat-" + "x" * 20, "[REDACTED:GITLAB_TOKEN]"),
        ("xoxb-" + "1234567890-abc", "[REDACTED:SLACK_TOKEN]"),
        ("sk_live_" + "a" * 24, "[REDACTED:STRIPE_KEY]"),
        ("sk-proj-" + "a" * 40, "[REDACTED:API_KEY]"),
        ("AIza" + "b" * 35, "[REDACTED:GOOGLE_API_KEY]"),
        ("crsr_" + "c" * 32, "[REDACTED:CURSOR_KEY]"),
    ],
)
def test_prefixed_tokens_are_redacted(raw, placeholder, tmp_path):
    record = {"tool_calls": [{"tool_input": {"command": f"export TOKEN={raw} && run"}}]}

    out = _redact(record, tmp_path)

    assert out["tool_calls"][0]["tool_input"]["command"] == f"export TOKEN={placeholder} && run"


def test_git_remote_token_and_url_password(tmp_path):
    command = (
        f"git remote set-url origin https://{GH}@github.com/o/r.git; "
        "psql postgres://app:hunter2secret@db:5432/x"
    )

    out = _redact({"command": command}, tmp_path)["command"]

    assert GH not in out
    assert "hunter2secret" not in out
    assert "https://[REDACTED:GITHUB_TOKEN]@github.com/o/r.git" in out
    assert "postgres://app:[REDACTED:URL_PASSWORD]@db:5432/x" in out


def test_private_key_block_in_written_file(tmp_path):
    key = "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAB3Nza\nmore\n-----END OPENSSH PRIVATE KEY-----"

    out = _redact({"file_diffs": [{"after": f"key = '''{key}'''"}]}, tmp_path)

    assert out["file_diffs"][0]["after"] == "key = '''[REDACTED:PRIVATE_KEY]'''"


def test_ordinary_text_is_untouched(tmp_path):
    record = {
        "messages": [
            {"content": "use sk-learn? task-123, ghp_short, https://example.com/a:b@c is fine"}
        ]
    }

    assert _redact(record, tmp_path) == record


def test_env_placeholder_in_url_is_not_double_wrapped(tmp_path):
    (tmp_path / ".env").write_text("DB_PASSWORD=Sup3rS3cretValue99\n")
    command = "psql postgres://app:Sup3rS3cretValue99@db/x"

    out = _redact({"command": command}, tmp_path)["command"]

    assert out == "psql postgres://app:[REDACTED:DB_PASSWORD]@db/x"
