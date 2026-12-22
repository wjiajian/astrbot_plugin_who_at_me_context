"""Shared fixtures and a realistic SnowLuma v2.4.2 OneBot simulator."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from who_at_me.messages import parse_message_id
from who_at_me.onebot import OneBotClient

UNFORWARDABLE_IN_SIM = frozenset(
    {"file", "forward", "poke", "flash_file", "inline_keyboard"}
)
ALLOWED_CUSTOM_SEGMENT_TYPES = frozenset(
    {
        "text",
        "face",
        "at",
        "image",
        "record",
        "video",
        "json",
        "xml",
        "markdown",
        "mface",
        "reply",
    }
)
MAX_FORWARD_DEPTH = 3


def make_msg(
    message_id: int,
    user_id: int,
    segments: list[dict[str, Any]],
    *,
    time: int = 1766369640,  # 2025-12-22 10:14:00+08:00
    nickname: str = "",
    card: str = "",
    group_id: int = 20001,
) -> dict[str, Any]:
    """Build a SnowLuma-style sanitized group history message dict."""
    return {
        "group_id": group_id,
        "message_id": message_id,
        "real_id": message_id,
        "user_id": user_id,
        "time": time,
        "message_type": "group",
        "sender": {
            "user_id": user_id,
            "nickname": nickname or f"用户{user_id}",
            "card": card,
        },
        "message": segments,
    }


def text_seg(text: str) -> dict[str, Any]:
    return {"type": "text", "data": {"text": text}}


def at_seg(qq: int | str) -> dict[str, Any]:
    return {"type": "at", "data": {"qq": str(qq)}}


def reply_seg(msg_id: int | str) -> dict[str, Any]:
    return {"type": "reply", "data": {"id": str(msg_id)}}


def image_seg(file: str = "pic.png", *, flash: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {"file": file, "url": f"https://example.invalid/{file}"}
    if flash:
        data["type"] = "flash"
    return {"type": "image", "data": data}


def face_seg(face_id: int | str, **extra: Any) -> dict[str, Any]:
    return {"type": "face", "data": {"id": str(face_id), **extra}}


class SimActionFailed(Exception):
    """Test error carrying a real aiocqhttp-compatible `.result` dict."""

    def __init__(self, retcode: int, wording: str) -> None:
        self.result: dict[str, Any] = {
            "status": "failed",
            "retcode": retcode,
            "data": None,
            "wording": wording,
        }
        super().__init__(self.__repr__())

    @property
    def retcode(self) -> int:
        return int(self.result["retcode"])

    def __repr__(self) -> str:
        return (
            "<ActionFailed "
            + ", ".join(f"{k}={v!r}" for k, v in self.result.items())
            + ">"
        )

    __str__ = __repr__


@dataclass
class HistoryCall:
    group_id: int
    message_id: int
    count: int
    reverse_order: bool
    self_id: Any = None


@dataclass
class SentForwardCall:
    group_id: int
    messages: list[dict[str, Any]]
    source: str | None
    summary: str | None
    prompt: str | None
    news: list[dict[str, str]] | None
    message_id: int
    self_id: Any = None


@dataclass
class MockSnowLumaServer:
    """Simulates SnowLuma v2.4.2 history, get_msg, upload_forward_msg, and send_group_forward_msg."""

    group_messages: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    extra_stored_messages: dict[int, dict[str, Any]] = field(default_factory=dict)
    missing_in_get_msg: set[int] = field(default_factory=set)
    bad_message_ids: set[int] = field(default_factory=set)
    unknown_anchors: set[int] = field(default_factory=set)
    short_page_counts: list[int | None] = field(default_factory=list)
    reject_nested: bool = False
    reject_face_result_id: bool = True
    fail_send_calls: set[int] = field(default_factory=set)
    send_failure_modes: dict[int, tuple[int, str]] = field(default_factory=dict)
    timeout_on_send_call: int | None = None
    network_error_on_send_call: int | None = None
    timeout_on_upload_call: int | None = None
    timeout_on_probe_id: int | None = None
    history_delay: float = 0.0
    probe_delay: float = 0.0
    get_msg_delay: float = 0.0
    history_error: Exception | None = None
    get_msg_error: Exception | None = None
    action_failed_factory: Any = None

    history_calls: list[HistoryCall] = field(default_factory=list)
    get_msg_calls: list[int] = field(default_factory=list)
    upload_calls: list[tuple[int, list[dict[str, Any]]]] = field(default_factory=list)
    sent_forwards: list[SentForwardCall] = field(default_factory=list)

    _next_forward_msg_id: int = -900_000
    _send_attempt: int = 0
    _upload_attempt: int = 0
    _active_probes: int = 0
    max_concurrent_probes: int = 0
    _active_get_msg: int = 0
    max_concurrent_get_msg: int = 0

    def _raise_action_failed(self, retcode: int, wording: str) -> None:
        if self.action_failed_factory is not None:
            raise self.action_failed_factory(retcode, wording)
        raise SimActionFailed(retcode, wording)

    def set_group_messages(
        self, group_id: int, messages: Iterable[dict[str, Any]]
    ) -> None:
        self.group_messages[group_id] = list(messages)

    def make_client(self, *, self_id: int | str | None = None) -> OneBotClient:
        if self.action_failed_factory is None:
            exc_types: tuple[type[BaseException], ...] = (SimActionFailed,)
        else:
            sample = self.action_failed_factory(100, "")
            exc_types = (type(sample), SimActionFailed)
        return OneBotClient(
            self.call_action,
            self_id=self_id,
            action_failed_types=exc_types,
        )

    async def call_action(self, action: str, **params: Any) -> Any:
        if action == "get_group_msg_history":
            return await self._handle_history(params)
        if action == "get_msg":
            return await self._handle_get_msg(params)
        if action == "upload_forward_msg":
            return await self._handle_upload(params)
        if action == "send_group_forward_msg":
            return await self._handle_send_forward(params)
        self._raise_action_failed(1404, f"unknown action: {action}")

    async def _handle_history(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.history_delay > 0:
            await asyncio.sleep(self.history_delay)
        if self.history_error is not None:
            raise self.history_error

        group_id = int(params["group_id"])
        message_id = int(params.get("message_id", 0))
        raw_count = int(params.get("count", 20))
        # Match SnowLuma normalizeHistoryCount: count <= 0 defaults to 20, cap 200.
        count = 20 if raw_count <= 0 else min(raw_count, 200)
        reverse_order = bool(params.get("reverse_order", True))

        call_index = len(self.history_calls)
        self.history_calls.append(
            HistoryCall(
                group_id=group_id,
                message_id=message_id,
                count=count,
                reverse_order=reverse_order,
                self_id=params.get("self_id"),
            )
        )

        msgs = self.group_messages.get(group_id, [])
        if not msgs:
            return {"messages": []}

        if message_id != 0:
            if message_id in self.unknown_anchors:
                return {"messages": []}
            anchor_idx = next(
                (
                    idx
                    for idx, m in enumerate(msgs)
                    if parse_message_id(m.get("message_id")) == message_id
                ),
                None,
            )
            if anchor_idx is None:
                return {"messages": []}
            window = msgs[: anchor_idx + 1] if reverse_order else msgs[anchor_idx:]
        else:
            window = list(msgs)

        effective_count = count
        if (
            call_index < len(self.short_page_counts)
            and self.short_page_counts[call_index] is not None
        ):
            effective_count = min(effective_count, self.short_page_counts[call_index])

        if message_id != 0 and not reverse_order:
            selected = window[:effective_count]
        else:
            selected = window[-effective_count:] if effective_count > 0 else []

        return {"messages": [dict(m) for m in selected]}

    async def _handle_get_msg(self, params: dict[str, Any]) -> dict[str, Any]:
        msg_id = parse_message_id(params.get("message_id"))
        self.get_msg_calls.append(msg_id)
        if msg_id == 0:
            self._raise_action_failed(1400, "invalid message_id")

        self._active_get_msg += 1
        self.max_concurrent_get_msg = max(
            self.max_concurrent_get_msg, self._active_get_msg
        )
        try:
            if self.get_msg_delay > 0:
                await asyncio.sleep(self.get_msg_delay)
            if self.get_msg_error is not None:
                raise self.get_msg_error
            if msg_id in self.missing_in_get_msg:
                self._raise_action_failed(100, "message not found")
            if msg_id in self.extra_stored_messages:
                return dict(self.extra_stored_messages[msg_id])
            for msgs in self.group_messages.values():
                for msg in msgs:
                    if parse_message_id(msg.get("message_id")) == msg_id:
                        return dict(msg)
            self._raise_action_failed(100, "message not found")
        finally:
            self._active_get_msg -= 1
        raise AssertionError("unreachable")

    async def _handle_upload(self, params: dict[str, Any]) -> dict[str, Any]:
        self._upload_attempt += 1
        group_id = int(params.get("group_id", 0))
        messages = params.get("messages")
        self.upload_calls.append((group_id, messages))

        self._active_probes += 1
        self.max_concurrent_probes = max(
            self.max_concurrent_probes, self._active_probes
        )
        try:
            if self.probe_delay > 0:
                await asyncio.sleep(self.probe_delay)
            if self.timeout_on_upload_call == self._upload_attempt:
                raise TimeoutError("upload_forward_msg timed out")
            if (
                self.timeout_on_probe_id is not None
                and isinstance(messages, list)
                and any(
                    parse_message_id(item.get("data", {}).get("id"))
                    == self.timeout_on_probe_id
                    for item in messages
                    if isinstance(item, dict)
                )
            ):
                raise TimeoutError("probe timed out")
            self._validate_nodes(group_id, messages, depth=0)
        finally:
            self._active_probes -= 1

        res_id = f"res_{len(self.upload_calls)}"
        return {"res_id": res_id, "forward_id": res_id, "message_id": 0}

    async def _handle_send_forward(self, params: dict[str, Any]) -> dict[str, Any]:
        self._send_attempt += 1
        attempt = self._send_attempt

        if self.timeout_on_send_call == attempt:
            raise TimeoutError("send_group_forward_msg timed out")
        if self.network_error_on_send_call == attempt:
            raise ConnectionError("websocket disconnected")

        group_id = int(params["group_id"])
        messages = params.get("messages")
        self._validate_top_preview(params)
        has_nested = self._validate_nodes(group_id, messages, depth=0)

        if attempt in self.send_failure_modes:
            retcode, wording = self.send_failure_modes[attempt]
            self._raise_action_failed(retcode, wording)
        if self.reject_nested and has_nested:
            self._raise_action_failed(
                100,
                "send group message rejected: result=120 err=nested forward rejected",
            )
        if attempt in self.fail_send_calls:
            self._raise_action_failed(
                100,
                f"send group message rejected: result=120 err=attempt {attempt}",
            )

        self._next_forward_msg_id -= 1
        msg_id = self._next_forward_msg_id
        self.sent_forwards.append(
            SentForwardCall(
                group_id=group_id,
                messages=messages,
                source=params.get("source"),
                summary=params.get("summary"),
                prompt=params.get("prompt"),
                news=params.get("news"),
                message_id=msg_id,
                self_id=params.get("self_id"),
            )
        )
        return {
            "message_id": msg_id,
            "res_id": f"sent_{abs(msg_id)}",
            "forward_id": f"sent_{abs(msg_id)}",
        }

    def _validate_top_preview(self, params: dict[str, Any]) -> None:
        for field_name in ("source", "summary", "prompt"):
            if field_name in params and not isinstance(params[field_name], str):
                self._raise_action_failed(1400, f"{field_name} must be a string")
        if "news" in params:
            news = params["news"]
            if not isinstance(news, list) or not all(
                isinstance(item, dict) and isinstance(item.get("text"), str)
                for item in news
            ):
                self._raise_action_failed(1400, "news must be list of {text: str}")

    def _validate_nodes(
        self,
        group_id: int,
        messages: Any,
        *,
        depth: int,
    ) -> bool:
        if depth >= MAX_FORWARD_DEPTH:
            self._raise_action_failed(1400, "forward nesting depth exceeded")
        if not isinstance(messages, list) or not messages:
            self._raise_action_failed(1400, "forward messages must be a non-empty list")

        has_nested = False
        by_id = {
            parse_message_id(m.get("message_id")): m
            for m in self.group_messages.get(group_id, [])
        }

        for item in messages:
            if not isinstance(item, dict) or item.get("type") != "node":
                self._raise_action_failed(1400, "every item must be a node segment")
            data = item.get("data")
            if not isinstance(data, dict):
                self._raise_action_failed(1400, "node data must be an object")

            self._validate_node_metadata(data)

            raw_id = data.get("id", data.get("message_id"))
            if raw_id is not None and raw_id != "":
                msg_id = parse_message_id(raw_id)
                if msg_id == 0:
                    self._raise_action_failed(1400, "invalid message_id 0")
                if msg_id in self.bad_message_ids:
                    self._raise_action_failed(
                        100,
                        f"historical media metadata is incomplete: {msg_id}",
                    )
                msg = by_id.get(msg_id)
                if msg is None:
                    self._raise_action_failed(
                        1400,
                        f"forward node message_id not found: {msg_id}",
                    )
                self._validate_historical_segments(msg.get("message", []))
                continue

            content = data.get("content")
            if not isinstance(content, list) or not content:
                self._raise_action_failed(1400, "custom node content is empty")

            if all(
                isinstance(seg, dict) and seg.get("type") == "node" for seg in content
            ):
                has_nested = True
                self._validate_nodes(group_id, content, depth=depth + 1)
            else:
                self._validate_custom_segments(content)

        return has_nested

    def _validate_node_metadata(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if key in ("content", "message"):
                continue
            if key == "news":
                if not isinstance(value, list) or not all(
                    isinstance(item, dict) and isinstance(item.get("text"), str)
                    for item in value
                ):
                    self._raise_action_failed(
                        1400, "node news must be list of {text: str}"
                    )
                continue
            if key in ("title", "source", "summary", "prompt"):
                if not isinstance(value, str):
                    self._raise_action_failed(1400, f"node {key} must be a string")
                continue
            if not isinstance(value, str | int | float | bool | type(None)):
                self._raise_action_failed(1400, f"node {key} must be scalar")

    def _validate_face_data(self, data: dict[str, Any]) -> None:
        raw_id = data.get("id")
        if isinstance(raw_id, bool) or raw_id is None:
            self._raise_action_failed(1400, "face.id is required")
        try:
            face_id = int(str(raw_id).strip())
        except ValueError:
            self._raise_action_failed(1400, "face.id must be an integer")
        if face_id < 0:
            self._raise_action_failed(1400, "face.id must be non-negative")
        if "resultId" in data:
            result_id = data["resultId"]
            if self.reject_face_result_id or not str(result_id or "").strip():
                self._raise_action_failed(
                    1400,
                    f"face.resultId requires animation metadata for face {face_id}",
                )
        if "large" in data and not isinstance(data["large"], bool):
            self._raise_action_failed(1400, "face.large must be a boolean")

    def _validate_historical_segments(self, segments: Any) -> None:
        if not isinstance(segments, list) or not segments:
            self._raise_action_failed(1400, "empty message")
        types = [
            str(seg.get("type", "")).lower()
            for seg in segments
            if isinstance(seg, dict)
        ]
        if "video" in types and len(types) != 1:
            self._raise_action_failed(1400, "video must be the only segment")
        for seg, seg_type in zip(segments, types, strict=True):
            if seg_type in UNFORWARDABLE_IN_SIM:
                self._raise_action_failed(1400, f"unforwardable type: {seg_type}")
            data = seg.get("data") or {}
            if seg_type == "image" and str(data.get("type", "")).lower() == "flash":
                self._raise_action_failed(1400, "flash image cannot be forwarded")
            if seg_type == "face":
                self._validate_face_data(data)

    def _validate_custom_segments(self, segments: list[Any]) -> None:
        has_valid = False
        types: list[str] = []
        for seg in segments:
            if not isinstance(seg, dict):
                self._raise_action_failed(1400, "segment must be object")
            seg_type = str(seg.get("type", "")).lower()
            types.append(seg_type)
            data = seg.get("data")
            if not isinstance(data, dict):
                self._raise_action_failed(1400, "segment data must be object")
            if seg_type not in ALLOWED_CUSTOM_SEGMENT_TYPES:
                self._raise_action_failed(
                    1400, f"unsupported custom segment type: {seg_type}"
                )
            if seg_type == "text":
                text = str(data.get("text", ""))
                if text:
                    has_valid = True
            elif seg_type == "face":
                self._validate_face_data(data)
                has_valid = True
            else:
                has_valid = True
        if "video" in types and len(types) != 1:
            self._raise_action_failed(1400, "video must be the only segment")
        if not has_valid:
            self._raise_action_failed(1400, "custom node produced no elements")
