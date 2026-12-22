"""Tests for who_at_me.config."""

from __future__ import annotations

from who_at_me.config import Settings


def test_defaults_on_none_or_empty() -> None:
    assert Settings.from_mapping(None) == Settings()
    assert Settings.from_mapping({}) == Settings()


def test_clamping_boundaries() -> None:
    low = Settings.from_mapping(
        {
            "mention_count": 0,
            "context_size": -5,
            "scan_limit": 50,
            "cooldown_seconds": -10,
        }
    )
    assert low.mention_count == 1
    assert low.context_size == 0
    assert low.scan_limit == 200
    assert low.cooldown_seconds == 0

    high = Settings.from_mapping(
        {
            "mention_count": 999,
            "context_size": 100,
            "scan_limit": 99999,
            "cooldown_seconds": 10000,
        }
    )
    assert high.mention_count == 10
    assert high.context_size == 20
    assert high.scan_limit == 5000
    assert high.cooldown_seconds == 3600


def test_invalid_types_fall_back_to_defaults() -> None:
    cfg = Settings.from_mapping(
        {
            "mention_count": True,  # bool must NOT be treated as int 1
            "context_size": "not-a-number",
            "scan_limit": float("nan"),
            "cooldown_seconds": float("inf"),
            "include_at_all": "maybe",
            "include_bot_at": 42,
        }
    )
    assert cfg == Settings()


def test_string_coercion_and_booleans() -> None:
    cfg = Settings.from_mapping(
        {
            "mention_count": "7",
            "context_size": 12.0,
            "scan_limit": "500",
            "cooldown_seconds": "0",
            "include_at_all": "false",
            "include_bot_at": 0,
        }
    )
    assert cfg.mention_count == 7
    assert cfg.context_size == 12
    assert cfg.scan_limit == 500
    assert cfg.cooldown_seconds == 0
    assert cfg.include_at_all is False
    assert cfg.include_bot_at is False
