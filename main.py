"""AstrBot plugin entry point for '谁艾特我'."""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import Callable
from datetime import tzinfo
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At, AtAll
from astrbot.api.star import Context, Star

try:
    from aiocqhttp.exceptions import ActionFailed as _AiocqhttpActionFailed
except ImportError:  # pragma: no cover - aiocqhttp is installed with AstrBot
    _AiocqhttpActionFailed = None

from .who_at_me.config import Settings
from .who_at_me.forward import resolve_timezone
from .who_at_me.messages import (
    COMMAND_ALIASES,
    COMMAND_NAME,
    PROMPT_BUSY,
    PROMPT_COOLDOWN_TEMPLATE,
    PROMPT_GROUP_ONLY,
    PROMPT_NO_MENTIONS_TEMPLATE,
    PROMPT_PARTIAL_SEND_TEMPLATE,
    PROMPT_QUERY_FAILED,
    PROMPT_SEARCHING,
    PROMPT_SELF_ONLY,
    PROMPT_SEND_UNCERTAIN,
    parse_message_id,
)
from .who_at_me.onebot import OneBotClient
from .who_at_me.search import search_mentions
from .who_at_me.sender import UncertainSendError, send_mention_forwards

MAX_SENT_FORWARD_IDS = 50
WAITING_PROMPT_DELAY_SECONDS = 3.0
_ACTION_FAILED_TYPES: tuple[type[BaseException], ...] = (
    (_AiocqhttpActionFailed,) if _AiocqhttpActionFailed is not None else ()
)


def _has_extra_args_or_other_at(event: AstrMessageEvent) -> bool:
    """Return True if the command carried extra parameters or mentioned anyone other than the bot."""
    self_id = str(event.get_self_id() or "").strip()

    for comp in event.get_messages():
        if isinstance(comp, AtAll):
            return True
        if isinstance(comp, At):
            raw_qq = getattr(comp, "qq", None)
            qq = "" if raw_qq is None else str(raw_qq).strip()
            if qq and qq != self_id:
                return True

    raw = getattr(event.message_obj, "raw_message", None)
    raw_segments = raw.get("message") if isinstance(raw, dict) else None
    if isinstance(raw_segments, list):
        for seg in raw_segments:
            if not isinstance(seg, dict):
                continue
            if str(seg.get("type") or "").strip().lower() != "at":
                continue
            data = seg.get("data")
            raw_qq = data.get("qq") if isinstance(data, dict) else None
            qq = "" if raw_qq is None else str(raw_qq).strip()
            if qq and qq != self_id:
                return True

    normalized = re.sub(r"\s+", " ", (event.get_message_str() or "").strip())
    return len(normalized.split()) > 1


class WhoAtMeContextPlugin(Star):
    """Query recent @ mentions and their surrounding context in a QQ group."""

    def __init__(
        self,
        context: Context,
        config: AstrBotConfig | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(context)
        self.config = config
        self._storage: Any = None
        self._cooldowns: dict[tuple[str, str], float] = {}
        self._active_groups: set[tuple[str, str]] = set()
        self._waiting_tasks: set[asyncio.Task[None]] = set()
        self._clock: Callable[[], float] = time.monotonic
        self._waiting_delay: float = WAITING_PROMPT_DELAY_SECONDS

    async def initialize(self) -> None:
        """Bind plugin KV storage when supported by the host AstrBot version."""
        try:
            self._storage = self.context.storage
        except (AttributeError, RuntimeError):
            self._storage = None

    async def terminate(self) -> None:
        """Cancel any still-running waiting-prompt tasks on reload or disable."""
        tasks = list(self._waiting_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._waiting_tasks.clear()

    @filter.command(COMMAND_NAME, alias=set(COMMAND_ALIASES))
    @filter.platform_adapter_type(filter.PlatformAdapterType.AIOCQHTTP)
    async def who_at_me(self, event: AstrMessageEvent) -> None:
        """查询最近 @ 自己的群消息及上下文。"""
        # Clear any stale result from prior handlers before stopping propagation.
        # Every reply is sent directly via event.send() or OneBot call_action,
        # so downstream stages and LLM will not run and prompt texts won't be
        # mutated by ResultDecorateStage.
        event.clear_result()
        event.stop_event()

        group_id_str = str(event.get_group_id() or "").strip()
        if event.is_private_chat() or not group_id_str:
            await event.send(event.plain_result(PROMPT_GROUP_ONLY))
            return

        try:
            group_id = int(group_id_str)
        except ValueError:
            await event.send(event.plain_result(PROMPT_GROUP_ONLY))
            return
        if group_id <= 0:
            await event.send(event.plain_result(PROMPT_GROUP_ONLY))
            return

        if _has_extra_args_or_other_at(event):
            await event.send(event.plain_result(PROMPT_SELF_ONLY))
            return

        settings = Settings.from_mapping(self.config)
        platform_id = str(event.get_platform_id() or "default")
        user_id_str = str(event.get_sender_id() or "").strip()
        cooldown_key = (platform_id, user_id_str)

        remaining = self._remaining_cooldown(cooldown_key, settings.cooldown_seconds)
        if remaining > 0:
            wait_seconds = max(1, math.ceil(remaining))
            await event.send(
                event.plain_result(
                    PROMPT_COOLDOWN_TEMPLATE.format(seconds=wait_seconds)
                )
            )
            return

        # Atomic check-and-acquire with no await in between.
        group_key = (platform_id, group_id_str)
        if group_key in self._active_groups:
            await event.send(event.plain_result(PROMPT_BUSY))
            return
        self._active_groups.add(group_key)

        try:
            wake_prefixes, tz = self._read_runtime_config(event)
            sent_forward_ids = await self._load_sent_forward_ids(
                platform_id,
                group_id_str,
            )
            client = self._create_onebot_client(event)
            trigger_msg_id = parse_message_id(
                getattr(event.message_obj, "message_id", None)
            )
            bot_id = str(event.get_self_id() or "").strip()

            waiting_task = self._start_waiting_prompt(event)
            try:
                search_result = await search_mentions(
                    client=client,
                    group_id=group_id,
                    target_user_id=user_id_str,
                    bot_id=bot_id,
                    trigger_message_id=trigger_msg_id,
                    settings=settings,
                    wake_prefixes=wake_prefixes,
                    sent_forward_ids=sent_forward_ids,
                )
            finally:
                await self._cancel_waiting_prompt(waiting_task)

            if not search_result.windows:
                await event.send(
                    event.plain_result(
                        PROMPT_NO_MENTIONS_TEMPLATE.format(
                            scanned=search_result.scanned
                        )
                    )
                )
                self._record_cooldown(cooldown_key, settings.cooldown_seconds)
                return

            async def _on_sent(msg_id: int) -> None:
                await self._save_sent_forward_id(platform_id, group_id_str, msg_id)

            send_result = await send_mention_forwards(
                client=client,
                group_id=group_id,
                windows=search_result.windows,
                target_user_id=user_id_str,
                nicknames=search_result.nicknames,
                tz=tz,
                on_sent=_on_sent,
                logger=logger,
            )
            self._record_cooldown(cooldown_key, settings.cooldown_seconds)

            if send_result.failed_count > 0:
                try:
                    await event.send(
                        event.plain_result(
                            PROMPT_PARTIAL_SEND_TEMPLATE.format(
                                failed=send_result.failed_count
                            )
                        )
                    )
                except Exception:
                    logger.exception(
                        "Failed to send partial-failure notice (platform=%s, group=%s)",
                        platform_id,
                        group_id_str,
                    )
        except asyncio.CancelledError:
            raise
        except UncertainSendError:
            logger.exception(
                "who_at_me forward send outcome uncertain (platform=%s, group=%s, user=%s)",
                platform_id,
                group_id_str,
                user_id_str,
            )
            try:
                await event.send(event.plain_result(PROMPT_SEND_UNCERTAIN))
            except Exception:
                logger.exception(
                    "Failed to send uncertain-delivery prompt (platform=%s, group=%s)",
                    platform_id,
                    group_id_str,
                )
        except Exception:
            logger.exception(
                "who_at_me query failed (platform=%s, group=%s, user=%s)",
                platform_id,
                group_id_str,
                user_id_str,
            )
            try:
                await event.send(event.plain_result(PROMPT_QUERY_FAILED))
            except Exception:
                logger.exception(
                    "Failed to send failure prompt (platform=%s, group=%s)",
                    platform_id,
                    group_id_str,
                )
        finally:
            self._active_groups.discard(group_key)

    def _prune_cooldowns(self, now: float, cooldown_seconds: int) -> None:
        ttl = max(0, cooldown_seconds)
        expired_keys = [
            key
            for key, finished_at in self._cooldowns.items()
            if now - finished_at >= ttl
        ]
        for key in expired_keys:
            del self._cooldowns[key]

    def _remaining_cooldown(
        self,
        cooldown_key: tuple[str, str],
        cooldown_seconds: int,
    ) -> float:
        now = self._clock()
        self._prune_cooldowns(now, cooldown_seconds)
        if cooldown_seconds <= 0:
            return 0.0
        finished_at = self._cooldowns.get(cooldown_key)
        if finished_at is None:
            return 0.0
        remaining = cooldown_seconds - (now - finished_at)
        return remaining if remaining > 0 else 0.0

    def _record_cooldown(
        self,
        cooldown_key: tuple[str, str],
        cooldown_seconds: int,
    ) -> None:
        now = self._clock()
        self._prune_cooldowns(now, cooldown_seconds)
        if cooldown_seconds <= 0:
            return
        self._cooldowns[cooldown_key] = now

    def _start_waiting_prompt(self, event: AstrMessageEvent) -> asyncio.Task[None]:
        task = asyncio.create_task(self._waiting_prompt_worker(event))
        self._waiting_tasks.add(task)
        task.add_done_callback(self._waiting_tasks.discard)
        return task

    async def _waiting_prompt_worker(self, event: AstrMessageEvent) -> None:
        try:
            await asyncio.sleep(self._waiting_delay)
            await event.send(event.plain_result(PROMPT_SEARCHING))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Failed to send waiting prompt for who_at_me")

    async def _cancel_waiting_prompt(self, task: asyncio.Task[None]) -> None:
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                raise
        finally:
            if task.done():
                self._waiting_tasks.discard(task)

    def _read_runtime_config(self, event: AstrMessageEvent) -> tuple[list[str], tzinfo]:
        cfg: Any = None
        get_config = getattr(self.context, "get_config", None)
        if callable(get_config):
            try:
                cfg = get_config(umo=event.unified_msg_origin)
            except TypeError:
                cfg = get_config()
            except Exception:
                logger.warning("Failed to read AstrBot runtime config; using defaults")
                cfg = None

        raw_prefixes = cfg.get("wake_prefix") if isinstance(cfg, dict) else None
        if isinstance(raw_prefixes, list | tuple):
            wake_prefixes = [p for p in raw_prefixes if isinstance(p, str) and p]
        else:
            wake_prefixes = ["/"]

        tz_name = cfg.get("timezone") if isinstance(cfg, dict) else None
        tz = resolve_timezone(tz_name if isinstance(tz_name, str) else None)
        return wake_prefixes, tz

    def _create_onebot_client(self, event: AstrMessageEvent) -> OneBotClient:
        bot = getattr(event, "bot", None)
        call_action = getattr(bot, "call_action", None)
        if not callable(call_action):
            raise RuntimeError("aiocqhttp bot.call_action is unavailable")

        raw = getattr(event.message_obj, "raw_message", None)
        raw_self_id = raw.get("self_id") if isinstance(raw, dict) else None
        self_id = raw_self_id or event.get_self_id() or None

        return OneBotClient(
            call_action,
            self_id=self_id,
            action_failed_types=_ACTION_FAILED_TYPES,
        )

    def _resolve_storage(self) -> Any:
        if self._storage is not None:
            return self._storage
        try:
            self._storage = self.context.storage
            return self._storage
        except (AttributeError, RuntimeError):
            return None

    @staticmethod
    def _sent_forwards_kv_key(platform_id: str, group_id: str) -> str:
        return f"sent_forwards:{platform_id}:{group_id}"

    async def _kv_get(self, key: str, default: Any) -> Any:
        storage = self._resolve_storage()
        if storage is not None:
            return await storage.get(key, default)
        return await self.get_kv_data(key, default)

    async def _kv_set(self, key: str, value: Any) -> None:
        storage = self._resolve_storage()
        if storage is not None:
            await storage.set(key, value)
            return
        await self.put_kv_data(key, value)

    async def _load_sent_forward_ids(
        self,
        platform_id: str,
        group_id: str,
    ) -> set[int]:
        key = self._sent_forwards_kv_key(platform_id, group_id)
        try:
            raw = await self._kv_get(key, [])
        except Exception:
            logger.warning(
                "Failed to load sent forward IDs (platform=%s, group=%s)",
                platform_id,
                group_id,
            )
            return set()
        if not isinstance(raw, list):
            return set()
        ids: set[int] = set()
        for item in raw:
            msg_id = parse_message_id(item)
            if msg_id != 0:
                ids.add(msg_id)
        return ids

    async def _save_sent_forward_id(
        self,
        platform_id: str,
        group_id: str,
        message_id: int,
    ) -> None:
        if message_id == 0:
            return
        key = self._sent_forwards_kv_key(platform_id, group_id)
        try:
            raw = await self._kv_get(key, [])
            existing: list[int] = []
            if isinstance(raw, list):
                for item in raw:
                    parsed = parse_message_id(item)
                    if parsed != 0 and parsed != message_id:
                        existing.append(parsed)
            existing.append(message_id)
            trimmed = existing[-MAX_SENT_FORWARD_IDS:]
            await self._kv_set(key, trimmed)
        except Exception:
            logger.exception(
                "Failed to persist sent forward ID (platform=%s, group=%s)",
                platform_id,
                group_id,
            )
