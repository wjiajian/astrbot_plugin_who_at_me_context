"""Pure builders for nested and flat OneBot merged-forward payloads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .messages import (
    MentionKind,
    extract_sender_id,
    extract_sender_name,
    is_forwardable_by_id,
    parse_message_id,
    parse_timestamp,
    render_custom_content,
    render_preview_line,
    sanitize_single_line,
)
from .search import MentionWindow

OUTER_SOURCE = "谁艾特我"
OUTER_PROMPT = "[谁艾特我]"
MAX_OUTER_NEWS_LINES = 4


@dataclass(frozen=True)
class ForwardItem:
    """One mention window prepared for both nested and standalone forward sending."""

    inner_nodes: list[dict[str, Any]]
    outer_node: dict[str, Any]
    source: str
    news: list[dict[str, str]]
    summary: str
    prompt: str


@dataclass(frozen=True)
class ForwardPlan:
    """Complete nested forward payload plus deduplicated ID nodes for probing."""

    items: list[ForwardItem]
    nested_messages: list[dict[str, Any]]
    source: str
    news: list[dict[str, str]]
    summary: str
    prompt: str
    id_node_ids: list[int]


def resolve_timezone(tz_name: str | None) -> tzinfo:
    """Resolve an IANA timezone name, falling back to the system local timezone."""
    if isinstance(tz_name, str) and tz_name.strip():
        try:
            return ZoneInfo(tz_name.strip())
        except (ZoneInfoNotFoundError, ValueError, KeyError):
            pass
    return datetime.now().astimezone().tzinfo or UTC


def _format_timestamp(ts: int, *, tz: tzinfo, now: datetime) -> str:
    if ts <= 0:
        return ""
    msg_dt = datetime.fromtimestamp(ts, tz=tz)
    if msg_dt.year == now.year:
        return msg_dt.strftime("%m-%d %H:%M")
    return msg_dt.strftime("%Y-%m-%d %H:%M")


def format_mention_title(
    mention: Mapping[str, Any],
    *,
    kind: MentionKind,
    tz: tzinfo,
    now: datetime,
) -> str:
    """Format the inner forward title from `MentionWindow.kind`."""
    sender_name = sanitize_single_line(extract_sender_name(mention)) or "未知用户"
    if kind == "self":
        prefix = "你 @了自己"
    elif kind == "reply":
        prefix = f"{sender_name} 回复了你"
    elif kind == "all":
        prefix = f"{sender_name} @了全体成员"
    else:
        prefix = f"{sender_name} @了你"

    time_text = _format_timestamp(parse_timestamp(mention.get("time")), tz=tz, now=now)
    if time_text:
        return f"{prefix} · {time_text}"
    return prefix


def _node_user_id(msg: Mapping[str, Any]) -> str:
    return extract_sender_id(msg) or "0"


def _build_leaf_node(
    msg: Mapping[str, Any],
    *,
    nicknames: Mapping[str, str],
    bad_ids: AbstractSet[int],
) -> tuple[dict[str, Any], int | None]:
    msg_id = parse_message_id(msg.get("message_id"))
    if msg_id != 0 and msg_id not in bad_ids and is_forwardable_by_id(msg):
        return {"type": "node", "data": {"id": str(msg_id)}}, msg_id

    expired = msg_id != 0 and msg_id in bad_ids
    data: dict[str, Any] = {
        "user_id": _node_user_id(msg),
        "nickname": extract_sender_name(msg),
        "content": render_custom_content(msg, nicknames, expired=expired),
    }
    ts = parse_timestamp(msg.get("time"))
    if ts > 0:
        data["time"] = ts
    return {"type": "node", "data": data}, None


def build_forward_plan(
    windows: Sequence[MentionWindow],
    *,
    target_user_id: str,
    nicknames: Mapping[str, str],
    tz: tzinfo,
    now: datetime | None = None,
    bad_ids: AbstractSet[int] = frozenset(),
) -> ForwardPlan:
    """Build nested and flat forward structures for all mention windows."""
    current_time = now.astimezone(tz) if now is not None else datetime.now(tz=tz)

    items: list[ForwardItem] = []
    seen_id_nodes: set[int] = set()
    id_node_ids: list[int] = []

    for window in windows:
        inner_nodes: list[dict[str, Any]] = []
        for msg in (*window.before, window.mention, *window.after):
            node, used_id = _build_leaf_node(
                msg,
                nicknames=nicknames,
                bad_ids=bad_ids,
            )
            inner_nodes.append(node)
            if used_id is not None and used_id not in seen_id_nodes:
                seen_id_nodes.add(used_id)
                id_node_ids.append(used_id)

        title = format_mention_title(
            window.mention,
            kind=window.kind,
            tz=tz,
            now=current_time,
        )
        preview = render_preview_line(
            window.mention,
            nicknames,
            target_user_id=target_user_id,
        )
        news = [{"text": preview}]
        summary = f"查看 {len(inner_nodes)} 条消息"
        prompt = f"[{title}]"

        outer_data: dict[str, Any] = {
            "user_id": _node_user_id(window.mention),
            "nickname": extract_sender_name(window.mention),
            "content": inner_nodes,
            "source": title,
            "summary": summary,
            "prompt": prompt,
            "news": news,
        }
        mention_ts = parse_timestamp(window.mention.get("time"))
        if mention_ts > 0:
            outer_data["time"] = mention_ts

        outer_node: dict[str, Any] = {"type": "node", "data": outer_data}
        items.append(
            ForwardItem(
                inner_nodes=inner_nodes,
                outer_node=outer_node,
                source=title,
                news=news,
                summary=summary,
                prompt=prompt,
            )
        )

    outer_news = [{"text": item.source} for item in items[:MAX_OUTER_NEWS_LINES]]
    outer_summary = f"最近 {len(items)} 次 @"

    return ForwardPlan(
        items=items,
        nested_messages=[item.outer_node for item in items],
        source=OUTER_SOURCE,
        news=outer_news,
        summary=outer_summary,
        prompt=OUTER_PROMPT,
        id_node_ids=id_node_ids,
    )
