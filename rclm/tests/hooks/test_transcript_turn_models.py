"""Claude Code transcripts keep the model on every assistant turn (F1)."""

from rclm.hooks import transcript


def _assistant(model: str, text: str) -> dict:
    return {
        "type": "assistant",
        "timestamp": "t",
        "message": {
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": text}],
        },
    }


def test_each_assistant_turn_keeps_its_model():
    data = transcript._extract(
        [
            {"type": "user", "timestamp": "t", "message": {"role": "user", "content": "go"}},
            _assistant("claude-opus-4-5", "a"),
            _assistant("claude-haiku-4-5", "b"),
            _assistant("<synthetic>", "interrupted"),
        ]
    )

    assistants = [m for m in data.messages if m["role"] == "assistant"]
    assert [m.get("model") for m in assistants] == ["claude-opus-4-5", "claude-haiku-4-5", None]
    assert assistants[0]["model_source"] == "transcript"
    assert "model" not in data.messages[0]
    assert data.model == "claude-opus-4-5"
