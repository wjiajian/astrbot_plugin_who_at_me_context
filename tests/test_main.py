"""Tests for main.py plugin entry point loaded as a real package submodule."""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import MockSnowLumaServer, at_seg, make_msg, text_seg
from who_at_me.messages import (
    PROMPT_BUSY,
    PROMPT_GROUP_ONLY,
    PROMPT_NO_MENTIONS_TEMPLATE,
    PROMPT_PARTIAL_SEND_TEMPLATE,
    PROMPT_QUERY_FAILED,
    PROMPT_SEARCHING,
    PROMPT_SELF_ONLY,
    PROMPT_SEND_UNCERTAIN,
)

PLUGIN_DIR = Path(__file__).resolve().parent.parent
PKG_NAME = "astrbot_plugin_who_at_me_context"


def _ensure_astrbot_stubs() -> None:
    """Install minimal astrbot stubs if running pytest without AstrBot installed."""
    if "astrbot.api" in sys.modules:
        return
    try:
        import astrbot.api  # noqa: F401

        return
    except ImportError:
        pass

    astrbot_mod = types.ModuleType("astrbot")
    api_mod = types.ModuleType("astrbot.api")
    event_mod = types.ModuleType("astrbot.api.event")
    comp_mod = types.ModuleType("astrbot.api.message_components")
    star_mod = types.ModuleType("astrbot.api.star")

    class AstrBotConfig(dict):
        pass

    class Plain:
        def __init__(self, text: str) -> None:
            self.text = text

    class At:
        def __init__(self, qq: str | int = "", name: str = "") -> None:
            self.qq = str(qq)
            self.name = name

    class AtAll:
        pass

    class AstrMessageEvent:
        pass

    class _PlatformAdapterType:
        AIOCQHTTP = "aiocqhttp"

    class _Filter:
        PlatformAdapterType = _PlatformAdapterType

        @staticmethod
        def command(name: str, alias: set[str] | None = None):
            def decorator(fn):
                return fn

            return decorator

        @staticmethod
        def platform_adapter_type(platform_type: Any):
            def decorator(fn):
                return fn

            return decorator

    class Context:
        pass

    class Star:
        def __init__(self, context: Context) -> None:
            self.context = context
            self._kv: dict[str, Any] = {}

        async def get_kv_data(self, key: str, default: Any = None) -> Any:
            return self._kv.get(key, default)

        async def put_kv_data(self, key: str, value: Any) -> None:
            self._kv[key] = value

    api_mod.AstrBotConfig = AstrBotConfig  # type: ignore[attr-defined]
    api_mod.logger = logging.getLogger("test_who_at_me")  # type: ignore[attr-defined]
    event_mod.AstrMessageEvent = AstrMessageEvent  # type: ignore[attr-defined]
    event_mod.filter = _Filter  # type: ignore[attr-defined]
    comp_mod.At = At  # type: ignore[attr-defined]
    comp_mod.AtAll = AtAll  # type: ignore[attr-defined]
    comp_mod.Plain = Plain  # type: ignore[attr-defined]
    star_mod.Context = Context  # type: ignore[attr-defined]
    star_mod.Star = Star  # type: ignore[attr-defined]

    astrbot_mod.api = api_mod  # type: ignore[attr-defined]
    api_mod.event = event_mod  # type: ignore[attr-defined]
    api_mod.message_components = comp_mod  # type: ignore[attr-defined]
    api_mod.star = star_mod  # type: ignore[attr-defined]

    sys.modules["astrbot"] = astrbot_mod
    sys.modules["astrbot.api"] = api_mod
    sys.modules["astrbot.api.event"] = event_mod
    sys.modules["astrbot.api.message_components"] = comp_mod
    sys.modules["astrbot.api.star"] = star_mod


def _load_main_as_package() -> types.ModuleType:
    """Import `main.py` as `<plugin_pkg>.main` so relative imports are exercised."""
    if PKG_NAME not in sys.modules:
        pkg = types.ModuleType(PKG_NAME)
        pkg.__path__ = [str(PLUGIN_DIR)]  # type: ignore[attr-defined]
        sys.modules[PKG_NAME] = pkg
    return importlib.import_module(f"{PKG_NAME}.main")


_ensure_astrbot_stubs()

from aiocqhttp.exceptions import ActionFailed  # noqa: E402
from astrbot.api.message_components import At, AtAll  # noqa: E402

main_mod = _load_main_as_package()
WhoAtMeContextPlugin = main_mod.WhoAtMeContextPlugin


class FakeStorage:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    async def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    async def set(self, key: str, value: Any) -> None:
        self.data[key] = value


class FakeContext:
    def __init__(
        self,
        runtime_config: dict[str, Any] | None = None,
        *,
        with_storage: bool = True,
    ) -> None:
        self._runtime_config = runtime_config or {
            "wake_prefix": ["/"],
            "timezone": "Asia/Shanghai",
        }
        self._with_storage = with_storage
        self._storage = FakeStorage()

    @property
    def storage(self) -> FakeStorage:
        if not self._with_storage:
            raise RuntimeError("Access context.storage from a plugin callback")
        return self._storage

    def get_config(self, umo: str | None = None) -> dict[str, Any]:
        return self._runtime_config


@dataclass
class FakeMessageObj:
    message_id: str = "-1"
    self_id: str = "10000"
    group_id: str = "20001"
    message: list[Any] = field(default_factory=list)
    raw_message: dict[str, Any] | None = None


class FakeBot:
    def __init__(self, server: MockSnowLumaServer) -> None:
        self.call_action = server.call_action


class FakeEvent:
    def __init__(
        self,
        *,
        server: MockSnowLumaServer,
        message_str: str = "谁艾特我",
        group_id: str = "20001",
        sender_id: str = "20001",
        self_id: str = "10000",
        platform_id: str = "qq_main",
        message_id: str = "-1",
        messages: list[Any] | None = None,
        raw_segments: list[dict[str, Any]] | None = None,
        is_private: bool = False,
        fail_send_texts: set[str] | None = None,
    ) -> None:
        self._message_str = message_str
        self._group_id = "" if is_private else group_id
        self._sender_id = sender_id
        self._self_id = self_id
        self._platform_id = platform_id
        self._is_private = is_private
        self._stopped = False
        self._fail_send_texts = fail_send_texts or set()
        self.lifecycle_calls: list[str] = []
        self.sent_texts: list[str] = []
        self.bot = FakeBot(server)
        self.unified_msg_origin = (
            f"{platform_id}:{'FriendMessage' if is_private else 'GroupMessage'}:"
            f"{sender_id if is_private else group_id}"
        )
        raw_payload: dict[str, Any] = {"self_id": int(self_id)}
        if raw_segments is not None:
            raw_payload["message"] = raw_segments
        self.message_obj = FakeMessageObj(
            message_id=message_id,
            self_id=self_id,
            group_id=self._group_id,
            message=list(messages or []),
            raw_message=raw_payload,
        )

    def get_group_id(self) -> str:
        return self._group_id

    def is_private_chat(self) -> bool:
        return self._is_private

    def get_sender_id(self) -> str:
        return self._sender_id

    def get_self_id(self) -> str:
        return self._self_id

    def get_platform_id(self) -> str:
        return self._platform_id

    def get_message_str(self) -> str:
        return self._message_str

    def get_messages(self) -> list[Any]:
        return self.message_obj.message

    def clear_result(self) -> None:
        self.lifecycle_calls.append("clear_result")

    def stop_event(self) -> None:
        self.lifecycle_calls.append("stop_event")
        self._stopped = True

    def is_stopped(self) -> bool:
        return self._stopped

    def plain_result(self, text: str) -> str:
        return text

    async def send(self, message: Any) -> None:
        text = message if isinstance(message, str) else message.get_plain_text()
        if text in self._fail_send_texts:
            raise RuntimeError("send failed")
        self.sent_texts.append(text)


def _make_server(**kwargs: Any) -> MockSnowLumaServer:
    def _factory(retcode: int, wording: str) -> ActionFailed:
        return ActionFailed(
            {"status": "failed", "retcode": retcode, "data": None, "wording": wording}
        )

    return MockSnowLumaServer(action_failed_factory=_factory, **kwargs)


async def test_private_chat_rejected_and_clears_result_before_stop() -> None:
    server = _make_server()
    plugin = WhoAtMeContextPlugin(FakeContext(), {})
    await plugin.initialize()

    event = FakeEvent(server=server, is_private=True)
    await plugin.who_at_me(event)  # type: ignore[arg-type]

    assert event.lifecycle_calls[:2] == ["clear_result", "stop_event"]
    assert event.is_stopped() is True
    assert event.sent_texts == [PROMPT_GROUP_ONLY]
    assert len(server.history_calls) == 0


@pytest.mark.parametrize(
    ("message_str", "components", "raw_segments"),
    [
        ("谁艾特我 张三", [], None),
        ("谁@我 123456", [], None),
        ("谁艾特我", [At(qq="30001")], None),
        ("谁艾特我", [At(qq="all")], None),
        ("谁艾特我", [AtAll()], None),
        # Raw OneBot `at` caught even if adapter dropped the component
        (
            "谁艾特我",
            [],
            [
                {"type": "text", "data": {"text": "/谁艾特我"}},
                {"type": "at", "data": {"qq": "30001"}},
            ],
        ),
        (
            "谁艾特我",
            [],
            [
                {"type": "text", "data": {"text": "/谁艾特我"}},
                {"type": "at", "data": {"qq": "all"}},
            ],
        ),
    ],
)
async def test_extra_args_or_other_at_rejected(
    message_str: str,
    components: list[Any],
    raw_segments: list[dict[str, Any]] | None,
) -> None:
    server = _make_server()
    plugin = WhoAtMeContextPlugin(FakeContext(), {})
    await plugin.initialize()

    event = FakeEvent(
        server=server,
        message_str=message_str,
        messages=components,
        raw_segments=raw_segments,
    )
    await plugin.who_at_me(event)  # type: ignore[arg-type]

    assert event.is_stopped() is True
    assert event.sent_texts == [PROMPT_SELF_ONLY]
    assert len(server.history_calls) == 0


async def test_at_bot_invocation_allowed() -> None:
    server = _make_server()
    server.set_group_messages(
        20001,
        [
            make_msg(-2, 30001, [at_seg(20001), text_seg(" hi")]),
            make_msg(-1, 20001, [at_seg(10000), text_seg(" 谁@我")]),
        ],
    )
    plugin = WhoAtMeContextPlugin(FakeContext(), {})
    await plugin.initialize()

    event = FakeEvent(server=server, message_str="谁@我", messages=[At(qq="10000")])
    await plugin.who_at_me(event)  # type: ignore[arg-type]

    assert event.is_stopped() is True
    assert event.sent_texts == []
    assert len(server.sent_forwards) == 1
    assert server.sent_forwards[0].self_id == 10000


async def test_cooldown_enforced_pruned_and_lowering_takes_effect_immediately() -> None:
    now = 100.0
    server = _make_server(history_error=RuntimeError("boom"))
    cfg: dict[str, Any] = {"cooldown_seconds": 3600}
    plugin = WhoAtMeContextPlugin(FakeContext(), cfg)
    plugin._clock = lambda: now
    await plugin.initialize()

    # Error does NOT start cooldown.
    e_err = FakeEvent(server=server)
    await plugin.who_at_me(e_err)  # type: ignore[arg-type]
    assert e_err.sent_texts == [PROMPT_QUERY_FAILED]
    assert plugin._cooldowns == {}

    # Normal empty result records finished_at = 100.0.
    server.history_error = None
    server.set_group_messages(
        20001,
        [
            make_msg(-2, 30001, [text_seg("没人艾特")]),
            make_msg(-1, 20001, [text_seg("/谁艾特我")]),
        ],
    )
    e1 = FakeEvent(server=server)
    await plugin.who_at_me(e1)  # type: ignore[arg-type]
    assert e1.sent_texts == [PROMPT_NO_MENTIONS_TEMPLATE.format(scanned=1)]

    # Admin lowers cooldown_seconds from 3600 to 30!
    cfg["cooldown_seconds"] = 30
    now = 110.0  # 10s elapsed -> 20s remaining (NOT 30s!)
    e2 = FakeEvent(server=server)
    await plugin.who_at_me(e2)  # type: ignore[arg-type]
    assert e2.sent_texts == ["查询太频繁，请 20 秒后再试"]

    # 31s elapsed -> immediately allowed under the new 30s cooldown!
    now = 131.0
    e3 = FakeEvent(server=server)
    await plugin.who_at_me(e3)  # type: ignore[arg-type]
    assert e3.sent_texts == [PROMPT_NO_MENTIONS_TEMPLATE.format(scanned=1)]


async def test_group_concurrency_lock_and_release() -> None:
    gate = asyncio.Event()
    entered = asyncio.Event()
    server = _make_server()
    server.set_group_messages(
        20001,
        [
            make_msg(-2, 30001, [at_seg(20001), text_seg(" ping")]),
            make_msg(-1, 20001, [text_seg("/谁艾特我")]),
        ],
    )

    orig_call = server.call_action

    async def gated_call(action: str, **params: Any) -> Any:
        if action == "get_group_msg_history":
            entered.set()
            await gate.wait()
        return await orig_call(action, **params)

    server.call_action = gated_call  # type: ignore[method-assign]

    plugin = WhoAtMeContextPlugin(FakeContext(), {"cooldown_seconds": 0})
    await plugin.initialize()

    e1 = FakeEvent(server=server, sender_id="20001")
    e2 = FakeEvent(server=server, sender_id="20002")

    t1 = asyncio.create_task(plugin.who_at_me(e1))  # type: ignore[arg-type]
    await entered.wait()

    await plugin.who_at_me(e2)  # type: ignore[arg-type]
    assert e2.sent_texts == [PROMPT_BUSY]

    gate.set()
    await t1
    assert ("qq_main", "20001") not in plugin._active_groups
    assert len(server.sent_forwards) == 1


async def test_waiting_prompt_sent_when_slow_and_suppressed_when_fast() -> None:
    server = _make_server(history_delay=0.05)
    server.set_group_messages(
        20001,
        [
            make_msg(-2, 30001, [at_seg(20001), text_seg(" slow")]),
            make_msg(-1, 20001, [text_seg("/谁艾特我")]),
        ],
    )
    plugin = WhoAtMeContextPlugin(FakeContext(), {"cooldown_seconds": 0})
    await plugin.initialize()

    plugin._waiting_delay = 0.01
    e_slow = FakeEvent(server=server)
    await plugin.who_at_me(e_slow)  # type: ignore[arg-type]
    assert e_slow.sent_texts == [PROMPT_SEARCHING]
    assert len(server.sent_forwards) == 1

    e_prompt_fail = FakeEvent(server=server, fail_send_texts={PROMPT_SEARCHING})
    await plugin.who_at_me(e_prompt_fail)  # type: ignore[arg-type]
    assert len(server.sent_forwards) == 2

    server.history_delay = 0.0
    plugin._waiting_delay = 10.0
    e_fast = FakeEvent(server=server)
    await plugin.who_at_me(e_fast)  # type: ignore[arg-type]
    assert e_fast.sent_texts == []
    assert plugin._waiting_tasks == set()


async def test_cancellation_during_search_cleans_up_and_reraises() -> None:
    started = asyncio.Event()
    server = _make_server()

    async def hanging_call(action: str, **params: Any) -> Any:
        started.set()
        await asyncio.Future()

    server.call_action = hanging_call  # type: ignore[method-assign]

    plugin = WhoAtMeContextPlugin(FakeContext(), {"cooldown_seconds": 30})
    plugin._waiting_delay = 10.0
    await plugin.initialize()

    event = FakeEvent(server=server)
    task = asyncio.create_task(plugin.who_at_me(event))  # type: ignore[arg-type]
    await started.wait()

    assert ("qq_main", "20001") in plugin._active_groups
    assert len(plugin._waiting_tasks) == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert ("qq_main", "20001") not in plugin._active_groups
    assert len(plugin._waiting_tasks) == 0
    assert plugin._cooldowns == {}
    assert event.sent_texts == []


async def test_cancellation_during_cancel_waiting_prompt_is_not_swallowed() -> None:
    waiting_in_send = asyncio.Event()
    release_send = asyncio.Event()
    server = _make_server()
    server.set_group_messages(
        20001,
        [
            make_msg(-2, 30001, [at_seg(20001), text_seg(" hi")]),
            make_msg(-1, 20001, [text_seg("/谁艾特我")]),
        ],
    )
    orig_call = server.call_action

    async def wait_until_prompt_sending(action: str, **params: Any) -> Any:
        if action == "get_group_msg_history":
            await waiting_in_send.wait()
        return await orig_call(action, **params)

    server.call_action = wait_until_prompt_sending  # type: ignore[method-assign]

    class SlowCancelEvent(FakeEvent):
        async def send(self, message: Any) -> None:
            text = message if isinstance(message, str) else message.get_plain_text()
            if text == PROMPT_SEARCHING:
                waiting_in_send.set()
                try:
                    await release_send.wait()
                except asyncio.CancelledError:
                    await asyncio.sleep(0.02)
                    raise
            await super().send(message)

    plugin = WhoAtMeContextPlugin(FakeContext(), {"cooldown_seconds": 0})
    plugin._waiting_delay = 0.0
    await plugin.initialize()

    event = SlowCancelEvent(server=server)
    main_task = asyncio.create_task(plugin.who_at_me(event))  # type: ignore[arg-type]
    await waiting_in_send.wait()
    await asyncio.sleep(
        0.005
    )  # search_mentions returns and enters _cancel_waiting_prompt

    main_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await main_task

    # Forward MUST NOT have been sent, and group lock MUST be released!
    assert len(server.sent_forwards) == 0
    assert ("qq_main", "20001") not in plugin._active_groups
    await asyncio.sleep(0.03)
    assert len(plugin._waiting_tasks) == 0


async def test_terminate_cancels_running_waiting_tasks() -> None:
    server = _make_server()
    plugin = WhoAtMeContextPlugin(FakeContext(), {})
    plugin._waiting_delay = 60.0
    await plugin.initialize()

    event = FakeEvent(server=server)
    waiting = plugin._start_waiting_prompt(event)  # type: ignore[arg-type]
    assert len(plugin._waiting_tasks) == 1

    await plugin.terminate()
    assert waiting.cancelled()
    assert len(plugin._waiting_tasks) == 0


async def test_uncertain_send_replies_uncertain_prompt_without_cooldown() -> None:
    server = _make_server(
        send_failure_modes={
            1: (100, "group message delivery was not confirmed: no receipt")
        }
    )
    server.set_group_messages(
        20001,
        [
            make_msg(-2, 30001, [at_seg(20001), text_seg(" hi")]),
            make_msg(-1, 20001, [text_seg("/谁艾特我")]),
        ],
    )
    plugin = WhoAtMeContextPlugin(FakeContext(), {"cooldown_seconds": 30})
    await plugin.initialize()

    event = FakeEvent(server=server)
    await plugin.who_at_me(event)  # type: ignore[arg-type]

    assert event.sent_texts == [PROMPT_SEND_UNCERTAIN]
    assert plugin._cooldowns == {}
    assert ("qq_main", "20001") not in plugin._active_groups


async def test_partial_send_notifies_user_and_records_sent_ids_in_kv() -> None:
    server = _make_server(reject_nested=True, fail_send_calls={3})
    server.set_group_messages(
        20001,
        [
            make_msg(-10, 30001, [at_seg(20001), text_seg(" 一")]),
            make_msg(-9, 30001, [at_seg(20001), text_seg(" 二")]),
            make_msg(-1, 20001, [text_seg("/谁艾特我")]),
        ],
    )
    ctx = FakeContext()
    plugin = WhoAtMeContextPlugin(ctx, {"cooldown_seconds": 30})
    await plugin.initialize()

    event = FakeEvent(server=server)
    await plugin.who_at_me(event)  # type: ignore[arg-type]

    assert event.sent_texts == [PROMPT_PARTIAL_SEND_TEMPLATE.format(failed=1)]
    stored = ctx.storage.data.get("sent_forwards:qq_main:20001")
    assert stored == [server.sent_forwards[0].message_id]
    assert ("qq_main", "20001") in plugin._cooldowns


async def test_kv_fallback_to_get_put_kv_data_when_storage_unavailable() -> None:
    server = _make_server()
    server.set_group_messages(
        20001,
        [
            make_msg(-2, 30001, [at_seg(20001), text_seg(" hi")]),
            make_msg(-1, 20001, [text_seg("/谁艾特我")]),
        ],
    )
    ctx = FakeContext(with_storage=False)
    plugin = WhoAtMeContextPlugin(ctx, {"cooldown_seconds": 0})
    await plugin.initialize()
    assert plugin._storage is None

    event = FakeEvent(server=server)
    await plugin.who_at_me(event)  # type: ignore[arg-type]

    sent_id = server.sent_forwards[0].message_id
    loaded = await plugin._load_sent_forward_ids("qq_main", "20001")
    assert loaded == {sent_id}


async def test_sent_forward_ids_kv_capped_at_50_and_deduplicated() -> None:
    ctx = FakeContext()
    plugin = WhoAtMeContextPlugin(ctx, {})
    await plugin.initialize()

    for i in range(1, 61):
        await plugin._save_sent_forward_id("qq_main", "20001", -i)
    await plugin._save_sent_forward_id("qq_main", "20001", -15)

    stored = ctx.storage.data["sent_forwards:qq_main:20001"]
    assert len(stored) == 50
    assert stored[-1] == -15
    assert stored.count(-15) == 1
    assert -1 not in stored


async def test_cooldown_and_lock_isolated_by_platform_id() -> None:
    now = 100.0
    server = _make_server()
    server.set_group_messages(
        20001,
        [
            make_msg(-2, 30001, [text_seg("hi")]),
            make_msg(-1, 20001, [text_seg("/谁艾特我")]),
        ],
    )
    plugin = WhoAtMeContextPlugin(FakeContext(), {"cooldown_seconds": 30})
    plugin._clock = lambda: now
    await plugin.initialize()

    e_p1 = FakeEvent(server=server, platform_id="qq_a", sender_id="20001")
    e_p2 = FakeEvent(server=server, platform_id="qq_b", sender_id="20001")
    await plugin.who_at_me(e_p1)  # type: ignore[arg-type]
    await plugin.who_at_me(e_p2)  # type: ignore[arg-type]

    assert e_p1.sent_texts == [PROMPT_NO_MENTIONS_TEMPLATE.format(scanned=1)]
    assert e_p2.sent_texts == [PROMPT_NO_MENTIONS_TEMPLATE.format(scanned=1)]


def test_who_at_me_package_does_not_import_astrbot_or_aiocqhttp() -> None:
    import ast

    pkg_dir = PLUGIN_DIR / "who_at_me"
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                assert top not in {"astrbot", "aiocqhttp"}, (
                    f"{py_file.name} must not import {name}"
                )
