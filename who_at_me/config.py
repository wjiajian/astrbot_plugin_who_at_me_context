"""Plugin configuration loading with type fallback and range clamping."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

MENTION_COUNT_DEFAULT = 3
MENTION_COUNT_RANGE = (1, 10)

CONTEXT_SIZE_DEFAULT = 5
CONTEXT_SIZE_RANGE = (0, 20)

SCAN_LIMIT_DEFAULT = 1000
SCAN_LIMIT_RANGE = (200, 5000)

COOLDOWN_SECONDS_DEFAULT = 30
COOLDOWN_SECONDS_RANGE = (0, 3600)

INCLUDE_AT_ALL_DEFAULT = True
INCLUDE_BOT_AT_DEFAULT = True

_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off"})


def _parse_clamped_int(
    value: Any,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not math.isfinite(value):
            return default
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            parsed = int(text)
        except ValueError:
            return default
    else:
        return default

    return max(minimum, min(maximum, parsed))


def _parse_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value == 1:
            return True
        if value == 0:
            return False
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
    return default


@dataclass(frozen=True)
class Settings:
    """Validated and clamped runtime settings."""

    mention_count: int = MENTION_COUNT_DEFAULT
    context_size: int = CONTEXT_SIZE_DEFAULT
    scan_limit: int = SCAN_LIMIT_DEFAULT
    cooldown_seconds: int = COOLDOWN_SECONDS_DEFAULT
    include_at_all: bool = INCLUDE_AT_ALL_DEFAULT
    include_bot_at: bool = INCLUDE_BOT_AT_DEFAULT

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> Settings:
        if not isinstance(raw, Mapping):
            return cls()
        return cls(
            mention_count=_parse_clamped_int(
                raw.get("mention_count"),
                default=MENTION_COUNT_DEFAULT,
                minimum=MENTION_COUNT_RANGE[0],
                maximum=MENTION_COUNT_RANGE[1],
            ),
            context_size=_parse_clamped_int(
                raw.get("context_size"),
                default=CONTEXT_SIZE_DEFAULT,
                minimum=CONTEXT_SIZE_RANGE[0],
                maximum=CONTEXT_SIZE_RANGE[1],
            ),
            scan_limit=_parse_clamped_int(
                raw.get("scan_limit"),
                default=SCAN_LIMIT_DEFAULT,
                minimum=SCAN_LIMIT_RANGE[0],
                maximum=SCAN_LIMIT_RANGE[1],
            ),
            cooldown_seconds=_parse_clamped_int(
                raw.get("cooldown_seconds"),
                default=COOLDOWN_SECONDS_DEFAULT,
                minimum=COOLDOWN_SECONDS_RANGE[0],
                maximum=COOLDOWN_SECONDS_RANGE[1],
            ),
            include_at_all=_parse_bool(
                raw.get("include_at_all"),
                default=INCLUDE_AT_ALL_DEFAULT,
            ),
            include_bot_at=_parse_bool(
                raw.get("include_bot_at"),
                default=INCLUDE_BOT_AT_DEFAULT,
            ),
        )
