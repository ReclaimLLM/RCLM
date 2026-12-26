from rclm.bench_adapter import RCLMBenchAdapter, normalize_harness


def test_bench_adapter_uses_shipped_shell_compaction() -> None:
    adapter = RCLMBenchAdapter({"mechanisms": ["shell_compaction"]})
    output = "\n".join([f"line {index}" for index in range(200)])

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "exec_command",
            "tool_input": {"cmd": "cat build.log"},
            "tool_result": output,
            "is_error": False,
        }
    )

    assert result["status"] == "applied"
    assert result["mechanism"]
    assert len(result["transformed_result"]) < len(output)


def test_bench_adapter_accepts_exec_compaction_alias() -> None:
    adapter = RCLMBenchAdapter({"mechanisms": ["exec_compaction"]})
    output = "\n".join([f"line {index}" for index in range(200)])

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "exec_command",
            "tool_input": {"cmd": "cat build.log"},
            "tool_result": output,
            "is_error": False,
        }
    )

    assert result["status"] == "applied"
    assert len(result["transformed_result"]) < len(output)


def test_bench_adapter_reports_mcp_result_as_ineligible() -> None:
    adapter = RCLMBenchAdapter({"mechanisms": ["shell_compaction"]})

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "mcp__example",
            "tool_input": {},
            "tool_result": "large result",
            "is_error": False,
        }
    )

    assert result["status"] == "ineligible"
    assert result["transformed_result"] == "large result"


def test_bench_adapter_applies_test_filter() -> None:
    adapter = RCLMBenchAdapter({"mechanisms": ["test_filter"]})
    output = "\n".join(f"test_{index} PASSED" for index in range(40)) + "\n=== 40 passed ==="

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "Bash",
            "tool_input": {"command": "pytest tests/"},
            "tool_result": output,
            "is_error": False,
        }
    )

    assert result["status"] == "applied"
    assert result["mechanism"] == "test_filter"
    assert len(result["transformed_result"]) < len(output)


def test_bench_adapter_applies_json_whitespace() -> None:
    adapter = RCLMBenchAdapter({"mechanisms": ["json_whitespace"]})
    row = '{"k": "value", "n": 1}'
    body = "[\n" + ",\n".join(" " * 16 + row for _ in range(40)) + "\n]"

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "Bash",
            "tool_input": {"command": "curl example.test"},
            "tool_result": body,
            "is_error": False,
        }
    )

    assert result["status"] == "applied"
    assert result["mechanism"] == "json_whitespace"
    assert len(result["transformed_result"]) < len(body)


def test_bench_adapter_fails_open_when_new_mechanisms_are_ineligible() -> None:
    adapter = RCLMBenchAdapter(
        {
            "mechanisms": [
                "test_filter",
                "read_result_cap",
                "image_downscale",
                "cross_session_outline",
                "json_whitespace",
            ]
        }
    )

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "Bash",
            "tool_input": {"command": "echo hi"},
            "tool_result": "hi",
            "is_error": False,
        }
    )

    assert result["status"] == "ineligible"
    assert result["transformed_result"] == "hi"


def _numbered_python(lines: int) -> str:
    body = []
    for index in range(1, lines + 1):
        if index % 40 == 1:
            body.append(f"{index}\tdef function_{index}():")
        else:
            body.append(f"{index}\t    value_{index} = '{'x' * 48}'")
    return "\n".join(body) + "\n"


def test_bench_adapter_applies_read_result_cap_on_large_claude_read() -> None:
    adapter = RCLMBenchAdapter({"mechanisms": ["read_result_cap"], "harness": "claude-code"})
    output = _numbered_python(500)

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "Read",
            "tool_input": {"file_path": "/tmp/large.py"},
            "tool_result": output,
            "is_error": False,
            "session_id": "sid",
            "tool_call_id": "call-1",
        }
    )

    assert result["status"] == "applied"
    assert result["mechanism"] == "read_result_cap"
    assert len(result["transformed_result"]) < len(output)


def test_bench_adapter_applies_cross_session_outline_on_large_python_read() -> None:
    adapter = RCLMBenchAdapter({"mechanisms": ["cross_session_outline"], "harness": "claude"})
    output = _numbered_python(320)

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "Read",
            "tool_input": {"file_path": "/tmp/module.py"},
            "tool_result": output,
            "is_error": False,
        }
    )

    assert result["status"] == "applied"
    assert result["mechanism"] == "cross_session_outline"
    assert "Outline of" in result["transformed_result"]


def test_gemini_shell_compaction_is_explicitly_unsupported() -> None:
    adapter = RCLMBenchAdapter({"mechanisms": ["shell_compaction"], "harness": "gemini"})

    result = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "exec_command",
            "tool_input": {"cmd": "cat build.log"},
            "tool_result": "\n".join(f"line {index}" for index in range(200)),
            "is_error": False,
            "harness": "gemini",
        }
    )

    assert result["status"] == "unsupported"
    assert result["unsupported"] is True
    assert "unsupported" in (result["warning"] or "")
    assert adapter.handshake_metadata()["unsupported"] is True


def test_codex_partial_unsupported_still_runs_supported_mechanisms() -> None:
    adapter = RCLMBenchAdapter(
        {"mechanisms": ["read_result_cap", "hash_dedupe"], "provider": "codex"}
    )
    payload = "duplicate payload " * 80

    first = adapter.transform(
        {
            "sequence": 1,
            "tool_name": "exec_command",
            "tool_input": {"cmd": "printf"},
            "tool_result": payload,
            "is_error": False,
        }
    )
    second = adapter.transform(
        {
            "sequence": 2,
            "tool_name": "exec_command",
            "tool_input": {"cmd": "printf"},
            "tool_result": payload,
            "is_error": False,
        }
    )

    assert adapter.handshake_metadata()["unsupported_mechanisms"] == ["read_result_cap"]
    assert first["status"] in {"applied", "ineligible"}
    assert second["metadata"]["unsupported_mechanisms"] == ["read_result_cap"]
    assert second["status"] != "unsupported"


def test_normalize_harness_aliases() -> None:
    assert normalize_harness("claude-code") == "claude"
    assert normalize_harness("Claude") == "claude"
    assert normalize_harness("codex") == "codex"
