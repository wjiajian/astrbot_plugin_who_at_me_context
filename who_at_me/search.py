"""History pagination, reply target resolution, and mention-window extraction."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Settings
from .messages import (
    MentionKind,
    classify_mention,
    extract_reply_ids,
    extract_sender_id,
    is_noise_message,
    parse_message_id,
    parse_user_id_str,
    record_newest_nicknames,
)
from .onebot import OneBotActionFailed

PAGE_SIZE = 100
GET_MSG_MAX_CONCURRENCY = 4
MAX_EXTRA_REPLY_PAGES = 2


class HistoryClient(Protocol):
    async def get_group_msg_history(
        self,
        group_id: int,
        *,
        message_id: int = 0,
        count: int = 100,
        reverse_order: bool = True,
    ) -> list[dict[str, Any]]: ...

    async def get_msg(self, message_id: int) -> dict[str, Any]: ...


@dataclass(frozen=True)
class MentionWindow:
    """One mention hit together with its filtered surrounding context."""

    mention: dict[str, Any]
    before: list[dict[str, Any]]
    after: list[dict[str, Any]]
    kind: MentionKind


@dataclass(frozen=True)
class SearchResult:
    """Search output ordered newest-to-oldest, plus total scanned message count."""

    windows: list[MentionWindow]
    scanned: int
    nicknames: dict[str, str] = field(default_factory=dict)


def _extract_unseen_messages(
    page: Sequence[dict[str, Any]],
    seen_ids: AbstractSet[int],
) -> list[dict[str, Any]]:
    unseen: list[dict[str, Any]] = []
    page_seen: set[int] = set()
    for msg in page:
        msg_id = parse_message_id(msg.get("message_id"))
        if msg_id == 0 or msg_id in seen_ids or msg_id in page_seen:
            continue
        page_seen.add(msg_id)
        unseen.append(msg)
    return unseen


def _record_known_senders(
    known_senders: dict[int, str],
    messages: Sequence[Mapping[str, Any]],
) -> None:
    """Record message_id -> sender_user_id from all fetched messages (incl. noise/trigger)."""
    for msg in messages:
        msg_id = parse_message_id(msg.get("message_id"))
        if msg_id == 0:
            continue
        sender_id = extract_sender_id(msg)
        if sender_id:
            known_senders[msg_id] = sender_id


def _classify_all_hits(
    filtered_messages: Sequence[Mapping[str, Any]],
    *,
    target_user_id: str,
    bot_id: str,
    settings: Settings,
    known_senders: Mapping[int, str],
) -> list[tuple[int, MentionKind]]:
    hits: list[tuple[int, MentionKind]] = []
    for idx, msg in enumerate(filtered_messages):
        kind = classify_mention(
            msg,
            target_user_id=target_user_id,
            bot_id=bot_id,
            include_at_all=settings.include_at_all,
            include_bot_at=settings.include_bot_at,
            reply_senders=known_senders,
        )
        if kind is not None:
            hits.append((idx, kind))
    return hits


def _collect_pending_reply_candidates(
    filtered_messages: Sequence[Mapping[str, Any]],
    *,
    hits: Sequence[tuple[int, MentionKind]],
    mention_count: int,
    target_user_id: str,
    bot_id: str,
    known_senders: Mapping[int, str],
    get_msg_requested: AbstractSet[int],
) -> tuple[list[int], bool]:
    """Return `(reply_ids_to_fetch, has_pending_newer_unknown_reply)`.

    Only inspects non-hit messages newer than the current `mention_count`-th hit
    whose sender is neither the target user nor the bot.
    """
    target_id = parse_user_id_str(target_user_id)
    bot_id_str = parse_user_id_str(bot_id)
    hit_indices = {idx for idx, _ in hits}
    cutoff_idx = hits[-mention_count][0] if len(hits) >= mention_count else -1

    to_fetch: list[int] = []
    to_fetch_seen: set[int] = set()
    has_pending_unknown = False

    for idx in range(cutoff_idx + 1, len(filtered_messages)):
        if idx in hit_indices:
            continue
        msg = filtered_messages[idx]
        sender_id = extract_sender_id(msg)
        if sender_id == target_id or (bot_id_str and sender_id == bot_id_str):
            continue
        reply_ids = extract_reply_ids(msg)
        if not reply_ids:
            continue
        for reply_id in reply_ids:
            if reply_id in known_senders:
                continue
            has_pending_unknown = True
            if reply_id not in get_msg_requested and reply_id not in to_fetch_seen:
                to_fetch_seen.add(reply_id)
                to_fetch.append(reply_id)

    return to_fetch, has_pending_unknown


async def _fetch_reply_senders(
    client: HistoryClient,
    *,
    group_id: int,
    reply_ids: Sequence[int],
    known_senders: dict[int, str],
    max_concurrency: int = GET_MSG_MAX_CONCURRENCY,
) -> None:
    """Resolve unknown reply targets via `get_msg` with bounded concurrency.

    ActionFailed, non-group/wrong-group responses, or user_id == 0 leave the ID
    unknown (not cached as non-target) so later history pages can still resolve it.
    Network/timeout errors and cancellation propagate immediately.
    """
    if not reply_ids:
        return

    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def _fetch_one(reply_id: int) -> None:
        async with sem:
            try:
                data = await client.get_msg(reply_id)
            except OneBotActionFailed:
                return
            if not isinstance(data, Mapping):
                return
            if str(data.get("message_type") or "").strip().lower() != "group":
                return
            if parse_message_id(data.get("group_id")) != group_id:
                return
            sender_id = extract_sender_id(data)
            if sender_id:
                known_senders[reply_id] = sender_id

    tasks = [asyncio.create_task(_fetch_one(rid)) for rid in reply_ids]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def search_mentions(
    *,
    client: HistoryClient,
    group_id: int,
    target_user_id: str,
    bot_id: str,
    trigger_message_id: int,
    settings: Settings,
    wake_prefixes: Sequence[str] = ("/",),
    sent_forward_ids: AbstractSet[int] = frozenset(),
    page_size: int = PAGE_SIZE,
    get_msg_concurrency: int = GET_MSG_MAX_CONCURRENCY,
) -> SearchResult:
    """Paginate group history backwards to collect recent mentions and contexts."""
    trigger_id = parse_message_id(trigger_message_id)
    target_id = parse_user_id_str(target_user_id)

    seen_ids: set[int] = set()
    known_senders: dict[int, str] = {}
    if trigger_id != 0:
        seen_ids.add(trigger_id)
        if target_id:
            known_senders[trigger_id] = target_id

    get_msg_requested: set[int] = set()
    filtered_messages: list[dict[str, Any]] = []  # oldest -> newest
    nicknames: dict[str, str] = {}
    scanned = 0
    anchor = trigger_id
    is_first_page = True
    stopped_by_scan_limit = False
    extra_reply_pages_used = 0
    selected_hits: list[tuple[int, MentionKind]] = []

    while scanned < settings.scan_limit:
        remaining = settings.scan_limit - scanned
        # SnowLuma includes the anchor in reverse_order=True pages, and our
        # anchor is always either trigger_id or an already-seen oldest message.
        # Ask for remaining + 1 (capped at page_size) so remaining == 1 can
        # still advance past the anchor, while capping accepted new messages
        # below to guarantee scanned <= scan_limit.
        request_count = min(page_size, remaining + 1 if anchor != 0 else remaining)
        if request_count <= 0:
            break

        page = await client.get_group_msg_history(
            group_id,
            message_id=anchor,
            count=request_count,
            reverse_order=True,
        )

        if is_first_page and not page and anchor != 0:
            anchor = 0
            page = await client.get_group_msg_history(
                group_id,
                message_id=0,
                count=min(page_size, remaining),
                reverse_order=True,
            )
        is_first_page = False

        if not page:
            break

        # Record senders for ALL messages returned (including trigger & noise).
        _record_known_senders(known_senders, page)

        unseen = _extract_unseen_messages(page, seen_ids)
        if not unseen:
            break

        if len(unseen) > remaining:
            unseen = unseen[-remaining:]

        for msg in unseen:
            seen_ids.add(parse_message_id(msg.get("message_id")))

        scanned += len(unseen)
        record_newest_nicknames(nicknames, unseen)

        new_filtered = [
            msg
            for msg in unseen
            if not is_noise_message(
                msg,
                bot_id=bot_id,
                wake_prefixes=wake_prefixes,
                sent_forward_ids=sent_forward_ids,
            )
        ]
        if new_filtered:
            filtered_messages = new_filtered + filtered_messages

        hits = _classify_all_hits(
            filtered_messages,
            target_user_id=target_user_id,
            bot_id=bot_id,
            settings=settings,
            known_senders=known_senders,
        )

        to_fetch, has_pending_unknown = _collect_pending_reply_candidates(
            filtered_messages,
            hits=hits,
            mention_count=settings.mention_count,
            target_user_id=target_user_id,
            bot_id=bot_id,
            known_senders=known_senders,
            get_msg_requested=get_msg_requested,
        )
        if to_fetch:
            get_msg_requested.update(to_fetch)
            await _fetch_reply_senders(
                client,
                group_id=group_id,
                reply_ids=to_fetch,
                known_senders=known_senders,
                max_concurrency=get_msg_concurrency,
            )
            hits = _classify_all_hits(
                filtered_messages,
                target_user_id=target_user_id,
                bot_id=bot_id,
                settings=settings,
                known_senders=known_senders,
            )
            _, has_pending_unknown = _collect_pending_reply_candidates(
                filtered_messages,
                hits=hits,
                mention_count=settings.mention_count,
                target_user_id=target_user_id,
                bot_id=bot_id,
                known_senders=known_senders,
                get_msg_requested=get_msg_requested,
            )

        selected_hits = (
            hits[-settings.mention_count :]
            if len(hits) > settings.mention_count
            else hits
        )

        base_satisfied = (
            len(selected_hits) >= settings.mention_count
            and selected_hits[0][0] >= settings.context_size
        )
        if base_satisfied:
            if not has_pending_unknown:
                break
            if extra_reply_pages_used >= MAX_EXTRA_REPLY_PAGES:
                break
            extra_reply_pages_used += 1

        anchor = parse_message_id(unseen[0].get("message_id"))
        if scanned >= settings.scan_limit:
            stopped_by_scan_limit = True
            break
        if anchor == 0:
            break

    # Extra context page when scan_limit stopped paging before oldest hit had
    # full before-context. Never adds mentions, never alters selected_hits, and
    # does not count toward `scanned`.
    if (
        stopped_by_scan_limit
        and selected_hits
        and selected_hits[0][0] < settings.context_size
        and anchor != 0
    ):
        extra_page = await client.get_group_msg_history(
            group_id,
            message_id=anchor,
            count=page_size,
            reverse_order=True,
        )
        if extra_page:
            extra_unseen = _extract_unseen_messages(extra_page, seen_ids)
            if extra_unseen:
                record_newest_nicknames(nicknames, extra_unseen)
                extra_filtered = [
                    msg
                    for msg in extra_unseen
                    if not is_noise_message(
                        msg,
                        bot_id=bot_id,
                        wake_prefixes=wake_prefixes,
                        sent_forward_ids=sent_forward_ids,
                    )
                ]
                if extra_filtered:
                    filtered_messages = extra_filtered + filtered_messages
                    shift = len(extra_filtered)
                    selected_hits = [(idx + shift, kind) for idx, kind in selected_hits]

    windows: list[MentionWindow] = []
    for idx, kind in reversed(selected_hits):
        before_start = max(0, idx - settings.context_size)
        before = filtered_messages[before_start:idx]
        after = filtered_messages[idx + 1 : idx + 1 + settings.context_size]
        windows.append(
            MentionWindow(
                mention=filtered_messages[idx],
                before=before,
                after=after,
                kind=kind,
            )
        )

    return SearchResult(windows=windows, scanned=scanned, nicknames=nicknames)
