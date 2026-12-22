"""Forward sending with delivery certainty checks, binary-search probing, and fallback."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo
from typing import Any, Literal, Protocol

from .forward import build_forward_plan
from .onebot import OneBotActionFailed
from .search import MentionWindow

DEFAULT_PROBE_CONCURRENCY = 4

_QQ_REJECTED_PREFIX = "send group message rejected:"
_UNCERTAIN_WORDING_PREFIXES: tuple[str, ...] = (
    "send group message failed:",
    "failed to decode SendMessageResponse",
    "group message delivery was not confirmed",
)

OnSentCallback = Callable[[int], Awaitable[None]]
_FailureDisposition = Literal["not_sent", "qq_rejected", "uncertain"]


class UncertainSendError(Exception):
    """Raised when a forward send may already have reached the group and must not be retried."""


class ForwardClient(Protocol):
    async def send_group_forward_msg(
        self,
        group_id: int,
        messages: list[dict[str, Any]],
        *,
        source: str | None = None,
        summary: str | None = None,
        prompt: str | None = None,
        news: list[dict[str, str]] | None = None,
    ) -> int: ...

    async def upload_forward_msg(
        self,
        group_id: int,
        messages: list[dict[str, Any]],
    ) -> str: ...


@dataclass(frozen=True)
class SendResult:
    """Outcome of sending mention forwards."""

    message_ids: list[int]
    failed_count: int
    degraded: bool


def _error_summary(exc: BaseException) -> str:
    if isinstance(exc, OneBotActionFailed):
        text = exc.wording or str(exc)
    else:
        text = f"{type(exc).__name__}: {exc}"
    return text.replace("\n", " ")[:200]


def _error_retcode(exc: BaseException) -> int | None:
    return exc.retcode if isinstance(exc, OneBotActionFailed) else None


async def _notify_sent(
    on_sent: OnSentCallback | None,
    message_id: int,
    logger: logging.Logger | None,
) -> None:
    if on_sent is None or message_id == 0:
        return
    try:
        await on_sent(message_id)
    except Exception:
        if logger is not None:
            logger.exception("Failed to record sent forward message_id=%s", message_id)


async def _classify_send_failure(
    client: ForwardClient,
    *,
    group_id: int,
    messages: list[dict[str, Any]],
    exc: Exception,
) -> _FailureDisposition:
    """Determine whether a failed send is guaranteed unsent, QQ-rejected, or uncertain.

    Only returns `"not_sent"` or `"qq_rejected"` when we can prove the message
    was never delivered; everything else (including network/timeout errors and
    post-upload failures such as DB persistence errors) is `"uncertain"`.
    """
    if not isinstance(exc, OneBotActionFailed):
        return "uncertain"

    if exc.retcode == 1400:
        return "not_sent"

    wording = exc.wording
    if wording.startswith(_QQ_REJECTED_PREFIX):
        return "qq_rejected"
    if wording.startswith(_UNCERTAIN_WORDING_PREFIXES):
        return "uncertain"

    # Ambiguous ActionFailed (e.g. retcode == 100): re-upload the exact same
    # nodes via upload_forward_msg (no chat message sent).
    # - Still ActionFailed -> failed before send -> definitely not sent.
    # - Upload succeeds -> send stage itself may have delivered -> uncertain.
    # - Network/timeout error during recheck -> uncertain.
    try:
        await client.upload_forward_msg(group_id, messages)
    except OneBotActionFailed:
        return "not_sent"
    except Exception:
        return "uncertain"
    return "uncertain"


async def _locate_bad_id_nodes(
    client: ForwardClient,
    *,
    group_id: int,
    message_ids: Sequence[int],
    max_concurrency: int,
) -> set[int]:
    """Locate failing ID nodes via one whole-batch check plus binary search."""
    if not message_ids:
        return set()

    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def _batch_ok(ids: Sequence[int]) -> bool:
        async with sem:
            try:
                await client.upload_forward_msg(
                    group_id,
                    [{"type": "node", "data": {"id": str(mid)}} for mid in ids],
                )
            except OneBotActionFailed:
                return False
            return True

    async def _find_bad(ids: Sequence[int]) -> set[int]:
        if await _batch_ok(ids):
            return set()
        if len(ids) == 1:
            return {ids[0]}
        mid = len(ids) // 2
        left_task = asyncio.create_task(_find_bad(ids[:mid]))
        right_task = asyncio.create_task(_find_bad(ids[mid:]))
        try:
            left_bad, right_bad = await asyncio.gather(left_task, right_task)
        except BaseException:
            for task in (left_task, right_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(left_task, right_task, return_exceptions=True)
            raise
        return left_bad | right_bad

    return await _find_bad(message_ids)


async def send_mention_forwards(
    *,
    client: ForwardClient,
    group_id: int,
    windows: Sequence[MentionWindow],
    target_user_id: str,
    nicknames: Mapping[str, str],
    tz: tzinfo,
    now: datetime | None = None,
    on_sent: OnSentCallback | None = None,
    logger: logging.Logger | None = None,
    max_probe_concurrency: int = DEFAULT_PROBE_CONCURRENCY,
) -> SendResult:
    """Send nested mention forwards with certainty checks, binary probe, and flat fallback."""
    if not windows:
        return SendResult(message_ids=[], failed_count=0, degraded=False)

    fixed_now = now.astimezone(tz) if now is not None else datetime.now(tz=tz)

    plan = build_forward_plan(
        windows,
        target_user_id=target_user_id,
        nicknames=nicknames,
        tz=tz,
        now=fixed_now,
    )

    # Step 1 & 2: Initial nested send.
    try:
        msg_id = await client.send_group_forward_msg(
            group_id,
            plan.nested_messages,
            source=plan.source,
            summary=plan.summary,
            prompt=plan.prompt,
            news=plan.news,
        )
    except Exception as first_error:
        if logger is not None:
            logger.warning(
                "Nested forward send failed (group=%s, retcode=%s, error=%s)",
                group_id,
                _error_retcode(first_error),
                _error_summary(first_error),
            )
        disposition = await _classify_send_failure(
            client,
            group_id=group_id,
            messages=plan.nested_messages,
            exc=first_error,
        )
        if disposition == "uncertain":
            raise UncertainSendError(_error_summary(first_error)) from first_error
        last_action_error: Exception = first_error
    else:
        await _notify_sent(on_sent, msg_id, logger)
        return SendResult(
            message_ids=[msg_id] if msg_id != 0 else [],
            failed_count=0,
            degraded=False,
        )

    # Step 3 & 4: If QQ explicitly rejected (upload already succeeded), jump
    # straight to flat fallback; otherwise locate bad ID nodes via binary search.
    if disposition != "qq_rejected":
        bad_ids = await _locate_bad_id_nodes(
            client,
            group_id=group_id,
            message_ids=plan.id_node_ids,
            max_concurrency=max_probe_concurrency,
        )
        if bad_ids:
            if logger is not None:
                logger.warning(
                    "Located bad forward nodes (group=%s, bad_ids=%s)",
                    group_id,
                    sorted(bad_ids),
                )
            plan = build_forward_plan(
                windows,
                target_user_id=target_user_id,
                nicknames=nicknames,
                tz=tz,
                now=fixed_now,
                bad_ids=bad_ids,
            )
            try:
                msg_id = await client.send_group_forward_msg(
                    group_id,
                    plan.nested_messages,
                    source=plan.source,
                    summary=plan.summary,
                    prompt=plan.prompt,
                    news=plan.news,
                )
            except Exception as retry_error:
                if logger is not None:
                    logger.warning(
                        "Rebuilt nested forward send failed (group=%s, retcode=%s, error=%s)",
                        group_id,
                        _error_retcode(retry_error),
                        _error_summary(retry_error),
                    )
                retry_disposition = await _classify_send_failure(
                    client,
                    group_id=group_id,
                    messages=plan.nested_messages,
                    exc=retry_error,
                )
                if retry_disposition == "uncertain":
                    raise UncertainSendError(
                        _error_summary(retry_error)
                    ) from retry_error
                last_action_error = retry_error
            else:
                await _notify_sent(on_sent, msg_id, logger)
                return SendResult(
                    message_ids=[msg_id] if msg_id != 0 else [],
                    failed_count=0,
                    degraded=False,
                )

    # Step 5 & 6: Degrade to sending each mention window as an independent forward.
    sent_ids: list[int] = []
    succeeded_count = 0
    failed_count = 0
    total_items = len(plan.items)

    for index, item in enumerate(plan.items, start=1):
        try:
            msg_id = await client.send_group_forward_msg(
                group_id,
                item.inner_nodes,
                source=item.source,
                summary=item.summary,
                prompt=item.prompt,
                news=item.news,
            )
        except Exception as item_error:
            if logger is not None:
                logger.warning(
                    "Degraded forward send failed (group=%s, item=%d/%d, retcode=%s, error=%s)",
                    group_id,
                    index,
                    total_items,
                    _error_retcode(item_error),
                    _error_summary(item_error),
                )
            item_disposition = await _classify_send_failure(
                client,
                group_id=group_id,
                messages=item.inner_nodes,
                exc=item_error,
            )
            if item_disposition == "uncertain":
                raise UncertainSendError(_error_summary(item_error)) from item_error
            failed_count += 1
            last_action_error = item_error
            continue

        succeeded_count += 1
        if msg_id != 0:
            sent_ids.append(msg_id)
            await _notify_sent(on_sent, msg_id, logger)

    if succeeded_count == 0:
        raise last_action_error

    return SendResult(
        message_ids=sent_ids,
        failed_count=failed_count,
        degraded=True,
    )
