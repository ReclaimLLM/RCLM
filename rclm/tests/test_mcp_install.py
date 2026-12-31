from rclm import mcp_install


def test_codex_install_replaces_existing_reclaimllm_sections(tmp_path):
    config = tmp_path / "config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        "\n".join(
            [
                'model = "gpt-5"',
                "",
                "[mcp_servers.reclaimllm]",
                'command = "old"',
                "args = []",
                "",
                "[mcp_servers.reclaimllm.env]",
                'OLD = "1"',
                "",
                "[mcp_servers.supabase]",
                'url = "https://example.test/mcp"',
                "",
            ]
        ),
        encoding="utf-8",
    )

    mcp_install._install_codex_mcp(config, "/bin/rclm-mcp")

    text = config.read_text(encoding="utf-8")
    assert text.count("[mcp_servers.reclaimllm]") == 1
    assert "[mcp_servers.reclaimllm.env]" not in text
    assert 'command = "/bin/rclm-mcp"' in text
    assert 'args = ["--profile", "runtime"]' in text
    assert "tool_timeout_sec = 600" in text
    assert "[mcp_servers.supabase]" in text


def test_install_mcp_adds_gemini_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp_install, "_resolve_binary", lambda: "/bin/rclm-mcp")
    gemini_settings = tmp_path / ".gemini" / "settings.json"
    gemini_settings.parent.mkdir(parents=True, exist_ok=True)
    gemini_settings.write_text(
        '{"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "keep"}]}]}}',
        encoding="utf-8",
    )

    paths = mcp_install.install_mcp(use_global=False)

    assert gemini_settings.resolve() in [path.resolve() for path in paths]
    data = mcp_install._load_json(gemini_settings)
    assert data["hooks"]["SessionStart"][0]["hooks"][0]["command"] == "keep"
    assert data["mcpServers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }


def test_install_mcp_adds_antigravity_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp_install, "_resolve_binary", lambda: "/bin/rclm-mcp")

    paths = mcp_install.install_mcp(use_global=False, providers=["antigravity"])

    assert len(paths) == 1
    assert paths[0].resolve() == (tmp_path / ".agents" / "mcp_config.json").resolve()
    data = mcp_install._load_json(tmp_path / ".agents" / "mcp_config.json")
    assert data["mcpServers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }


def test_install_mcp_respects_providers_filter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp_install, "_resolve_binary", lambda: "/bin/rclm-mcp")

    paths = mcp_install.install_mcp(use_global=False, providers=["claude"])

    assert len(paths) == 1
    assert paths[0].resolve() == (tmp_path / ".claude" / "mcp.json").resolve()
    assert (tmp_path / ".claude" / "mcp.json").exists()
    assert not (tmp_path / ".gemini" / "settings.json").exists()
    assert not (tmp_path / ".cursor" / "mcp.json").exists()
    assert not (tmp_path / ".codex" / "config.toml").exists()
    assert not (tmp_path / ".agents" / "mcp_config.json").exists()
    assert not (tmp_path / ".vscode" / "mcp.json").exists()


def test_install_mcp_adds_copilot_vscode_config_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp_install, "_resolve_binary", lambda: "/bin/rclm-mcp")

    paths = mcp_install.install_mcp(use_global=False, providers=["copilot"])

    assert len(paths) == 1
    vscode_mcp = tmp_path / ".vscode" / "mcp.json"
    assert paths[0].resolve() == vscode_mcp.resolve()
    assert vscode_mcp.exists()
    data = mcp_install._load_json(vscode_mcp)
    assert data["servers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }


def test_install_mcp_adds_copilot_config_global(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(mcp_install, "_resolve_binary", lambda: "/bin/rclm-mcp")

    paths = mcp_install.install_mcp(use_global=True, providers=["copilot"])

    assert len(paths) == 1
    copilot_mcp = tmp_path / ".copilot" / "mcp-config.json"
    assert paths[0].resolve() == copilot_mcp.resolve()
    assert copilot_mcp.exists()
    data = mcp_install._load_json(copilot_mcp)
    assert data["mcpServers"]["reclaimllm"] == {
        "command": "/bin/rclm-mcp",
        "args": ["--profile", "runtime"],
        "timeout": 600_000,
    }


def test_install_mcp_defaults_claude_codex_cursor_vscode_to_runtime_profile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp_install, "_resolve_binary", lambda: "/bin/rclm-mcp")

    mcp_install.install_mcp(
        use_global=False,
        providers=["claude", "codex", "cursor", "vscode"],
    )

    claude_data = mcp_install._load_json(tmp_path / ".claude" / "mcp.json")
    cursor_data = mcp_install._load_json(tmp_path / ".cursor" / "mcp.json")
    vscode_data = mcp_install._load_json(tmp_path / ".vscode" / "mcp.json")
    codex_text = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")

    assert claude_data["mcpServers"]["reclaimllm"]["args"] == ["--profile", "runtime"]
    assert cursor_data["mcpServers"]["reclaimllm"]["args"] == ["--profile", "runtime"]
    assert vscode_data["servers"]["reclaimllm"]["args"] == ["--profile", "runtime"]
    assert 'args = ["--profile", "runtime"]' in codex_text
