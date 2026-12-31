from __future__ import annotations

import json

from rclm import _config


def test_compression_config_reads_legacy_flat_keys():
    settings = _config.compression_config(
        {"compress": False, "dedupe": True, "compression_thresholds": {"min_dedupe_chars": 700}}
    )
    assert settings["enabled"] is False
    assert settings["dedupe"] is True
    assert settings["min_dedupe_chars"] == 700


def test_save_migrates_flat_compression_keys(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"compress": True, "dedupe": True}))
    monkeypatch.setattr(_config, "CONFIG_PATH", config_path)
    _config.save(
        "https://example.test",
        "key",
        compression={
            "enabled": True,
            "dedupe": False,
            "test_filter": True,
            "min_dedupe_chars": 500,
            "test_filter_max_chars": 8000,
        },
    )
    saved = json.loads(config_path.read_text())
    assert "compress" not in saved
    assert "dedupe" not in saved
    assert saved["compression"]["dedupe"] is False


def test_org_force_enforcement_overrides_legacy_shadow_mode():
    policy = _config.effective_hook_policy(
        {
            "shadow_mode": True,
            "read_cache": True,
            "compression": {"enabled": True, "dedupe": True, "test_filter": True},
            "org_hook_policy": {
                "force_compression_enforcement": True,
                "policy_version": 4,
                "compression_modes": {},
            },
        },
        provider="claude",
    )

    assert policy.legacy_shadow is False
    assert policy.policy_version == 4
    assert policy.mechanisms["range_cache"]["mode"] == "enforce"
    assert policy.mechanisms["hash_dedupe"]["mode"] == "enforce"


def test_codex_unsupported_image_rewrite_stays_observe_only():
    policy = _config.effective_hook_policy(
        {
            "image_lifecycle": True,
            "org_hook_policy": {"force_compression_enforcement": True},
        },
        provider="codex",
    )

    assert policy.mechanisms["image_downscale"] == {
        "enabled": True,
        "mode": "observe",
        "supported": False,
        "source": "provider",
    }


def test_read_result_cap_defaults_off_and_ignores_org_force():
    policy = _config.effective_hook_policy(
        {"org_hook_policy": {"force_compression_enforcement": True}},
        provider="claude",
    )
    assert policy.enabled("read_result_cap") is False
    assert policy.mechanisms["read_result_cap"]["mode"] == "off"

    enforced = _config.effective_hook_policy(
        {
            "read_result_cap": "enforce",
            "org_hook_policy": {"force_compression_enforcement": True},
        },
        provider="claude",
    )
    assert enforced.mechanisms["read_result_cap"]["mode"] == "enforce"

    invalid = _config.effective_hook_policy({"read_result_cap": "always"}, provider="claude")
    assert invalid.enabled("read_result_cap") is False

    observe = _config.effective_hook_policy({"read_result_cap": "observe"}, provider="claude")
    assert observe.enabled("read_result_cap") is True
    assert observe.shadow_for("read_result_cap") is True

    forced_local = _config.effective_hook_policy(
        {
            "read_result_cap": "enforce",
            "shadow_mode": True,
        },
        provider="claude",
    )
    assert forced_local.shadow_for("read_result_cap") is True

    codex = _config.effective_hook_policy({"read_result_cap": "enforce"}, provider="codex")
    assert codex.mechanisms["read_result_cap"]["mode"] == "observe"
    assert codex.mechanisms["read_result_cap"]["supported"] is False

    settings = _config.read_result_cap_settings({})
    assert settings == {"tokens": 4000, "head_ratio": 0.7, "min_saved_tokens": 500}


def test_codex_and_cursor_support_exec_compaction():
    config = {"compression": {"enabled": True}}

    for provider in ("codex", "cursor"):
        policy = _config.effective_hook_policy(config, provider=provider)
        assert policy.mechanisms["exec_compaction"] == {
            "enabled": True,
            "mode": "enforce",
            "supported": True,
            "source": "local",
        }


def _modes(cfg, provider="claude"):
    policy = _config.effective_hook_policy(cfg, provider=provider)
    return {k: v["mode"] for k, v in policy.mechanisms.items()}


def test_mechanism_names_pinned():
    assert _config.COMPRESSION_MECHANISMS == (
        "exec_compaction",
        "test_filter",
        "range_cache",
        "hash_dedupe",
        "image_downscale",
        "cross_session_outline",
        "read_result_cap",
    )


def test_org_mode_turns_on_mechanism_member_disabled_when_overrides_disallowed():
    cfg = {
        "read_cache": False,
        "compression_overrides": {"range_cache": "off"},
        "org_hook_policy": {
            "force_compression_enforcement": True,
            "allow_member_overrides": False,
            "compression_modes": {"range_cache": "enforce", "hash_dedupe": "enforce"},
        },
    }
    policy = _config.effective_hook_policy(cfg, provider="claude")
    assert policy.mechanisms["range_cache"]["mode"] == "enforce"
    assert policy.mechanisms["range_cache"]["source"] == "org"
    assert policy.enabled("hash_dedupe")


def test_member_override_wins_when_allowed():
    cfg = {
        "read_cache": True,
        "compression_overrides": {"range_cache": "off", "cross_session_outline": "enforce"},
        "org_hook_policy": {
            "allow_member_overrides": True,
            "compression_modes": {"range_cache": "enforce", "cross_session_outline": "observe"},
        },
    }
    modes = _modes(cfg)
    assert modes["range_cache"] == "off"
    assert modes["cross_session_outline"] == "enforce"
    assert _config.effective_hook_policy(cfg).mechanisms["range_cache"]["source"] == "member"


def test_legacy_local_off_stays_off_when_overrides_allowed():
    cfg = {
        "read_cache": False,
        "org_hook_policy": {
            "allow_member_overrides": True,
            "compression_modes": {"range_cache": "enforce"},
        },
    }
    assert _modes(cfg)["range_cache"] == "off"


def test_member_override_ignored_when_disallowed_and_unknown_values_dropped():
    cfg = {
        "compression_overrides": {"range_cache": "off", "bogus": "enforce", "hash_dedupe": "loud"},
        "org_hook_policy": {"compression_modes": {"range_cache": "enforce"}},
    }
    assert _modes(cfg)["range_cache"] == "enforce"
    assert _config.member_overrides(cfg) == {"range_cache": "off"}


def test_unsupported_provider_caps_member_enforce_at_observe():
    cfg = {"compression_overrides": {"cross_session_outline": "enforce"}}
    assert _modes(cfg, provider="codex")["cross_session_outline"] == "observe"


def test_no_org_policy_applies_member_overrides_and_old_server_means_disallowed():
    assert (
        _modes({"compression_overrides": {"read_result_cap": "enforce"}})["read_result_cap"]
        == "enforce"
    )
    cfg = {
        "read_cache": True,
        "compression_overrides": {"range_cache": "off"},
        "org_hook_policy": {"force_compression_enforcement": True, "policy_version": 2},
    }
    assert _modes(cfg)["range_cache"] == "enforce"


def test_force_no_longer_enforces_image_downscale():
    cfg = {"image_lifecycle": False, "org_hook_policy": {"force_compression_enforcement": True}}
    assert _modes(cfg)["image_downscale"] == "off"
    cfg["image_lifecycle"] = True
    assert _modes(cfg)["image_downscale"] == "enforce"
