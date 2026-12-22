"""Tests for who_at_me.forward: ordering, titles, cross-year, placeholders, nested structure."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from tests.conftest import at_seg, face_seg, image_seg, make_msg, reply_seg, text_seg
from who_at_me.forward import build_forward_plan, format_mention_title, resolve_timezone
from who_at_me.search import MentionWindow

TZ = ZoneInfo("Asia/Shanghai")
NOW = datetime(2026, 12, 22, 12, 0, tzinfo=TZ)
USER_ID = "20001"
OTHER_ID = "30001"


def test_title_four_forms_cross_year_and_newline_sanitization() -> None:
    ts_same_year = int(datetime(2026, 12, 22, 10, 14, tzinfo=TZ).timestamp())
    ts_prev_year = int(datetime(2025, 12, 22, 10, 14, tzinfo=TZ).timestamp())

    direct_msg = make_msg(
        -1,
        int(OTHER_ID),
        [at_seg(USER_ID), text_seg(" hi")],
        time=ts_same_year,
        card="张三",
    )
    assert (
        format_mention_title(direct_msg, kind="direct", tz=TZ, now=NOW)
        == "张三 @了你 · 12-22 10:14"
    )

    reply_msg = make_msg(
        -5,
        int(OTHER_ID),
        [reply_seg(-100), text_seg(" 同意")],
        time=ts_same_year,
        card="张三",
    )
    assert (
        format_mention_title(reply_msg, kind="reply", tz=TZ, now=NOW)
        == "张三 回复了你 · 12-22 10:14"
    )

    all_msg = make_msg(
        -2,
        int(OTHER_ID),
        [at_seg("all"), text_seg(" 通知")],
        time=ts_same_year,
        nickname="李四",
    )
    assert (
        format_mention_title(all_msg, kind="all", tz=TZ, now=NOW)
        == "李四 @了全体成员 · 12-22 10:14"
    )

    self_msg = make_msg(
        -3,
        int(USER_ID),
        [at_seg(USER_ID), text_seg(" 记一下")],
        time=ts_same_year,
        card="小明",
    )
    assert (
        format_mention_title(self_msg, kind="self", tz=TZ, now=NOW)
        == "你 @了自己 · 12-22 10:14"
    )

    cross_year_msg = make_msg(
        -4,
        int(OTHER_ID),
        [at_seg(USER_ID), text_seg(" 去年")],
        time=ts_prev_year,
        card="张三",
    )
    assert (
        format_mention_title(cross_year_msg, kind="direct", tz=TZ, now=NOW)
        == "张三 @了你 · 2025-12-22 10:14"
    )

    # Regression: newline inside sender card must be replaced with space in title/news/prompt.
    multiline_msg = make_msg(
        -6,
        int(OTHER_ID),
        [at_seg(USER_ID), text_seg(" hi")],
        time=ts_same_year,
        card="张三\n带换行",
    )
    title = format_mention_title(multiline_msg, kind="direct", tz=TZ, now=NOW)
    assert title == "张三 带换行 @了你 · 12-22 10:14"
    plan = build_forward_plan(
        [MentionWindow(multiline_msg, [], [], kind="direct")],
        target_user_id=USER_ID,
        nicknames={},
        tz=TZ,
        now=NOW,
    )
    assert "\n" not in plan.news[0]["text"]
    assert "\n" not in plan.items[0].prompt


def test_resolve_timezone_fallback() -> None:
    assert resolve_timezone("Asia/Shanghai") == ZoneInfo("Asia/Shanghai")
    assert resolve_timezone("Invalid/Zone") is not None
    assert resolve_timezone("") is not None
    assert resolve_timezone(None) is not None


def test_nested_structure_leaf_nodes_and_preview_fields() -> None:
    ts1 = int(datetime(2026, 12, 22, 10, 14, tzinfo=TZ).timestamp())
    ts2 = int(datetime(2026, 12, 22, 9, 0, tzinfo=TZ).timestamp())

    before_flash = make_msg(
        -10,
        int(OTHER_ID),
        [image_seg("secret.png", flash=True)],
        time=ts1 - 10,
        card="张三",
    )
    mention_1 = make_msg(
        -11,
        int(OTHER_ID),
        [at_seg(USER_ID), text_seg(" 看这个")],
        time=ts1,
        card="张三",
    )
    after_text_video = make_msg(
        -12,
        int(OTHER_ID),
        [text_seg("视频在这"), {"type": "video", "data": {"file": "v.mp4"}}],
        time=ts1 + 10,
        card="张三",
    )
    after_only_video = make_msg(
        -13,
        int(OTHER_ID),
        [{"type": "video", "data": {"file": "solo.mp4"}}],
        time=ts1 + 20,
        card="张三",
    )

    mention_2 = make_msg(
        -20,
        int(OTHER_ID),
        [at_seg("all"), text_seg(" 公告 "), face_seg(5)],
        time=ts2,
        nickname="李四",
    )

    windows = [
        MentionWindow(
            mention=mention_1,
            before=[before_flash],
            after=[after_text_video, after_only_video],
            kind="direct",
        ),
        MentionWindow(mention=mention_2, before=[], after=[], kind="all"),
    ]

    plan = build_forward_plan(
        windows,
        target_user_id=USER_ID,
        nicknames={USER_ID: "小明"},
        tz=TZ,
        now=NOW,
    )

    assert plan.source == "谁艾特我"
    assert plan.summary == "最近 2 次 @"
    assert plan.prompt == "[谁艾特我]"
    assert plan.news == [
        {"text": "张三 @了你 · 12-22 10:14"},
        {"text": "李四 @了全体成员 · 12-22 09:00"},
    ]

    assert len(plan.nested_messages) == 2
    outer0 = plan.nested_messages[0]["data"]
    assert outer0["user_id"] == OTHER_ID
    assert outer0["nickname"] == "张三"
    assert outer0["time"] == ts1
    assert outer0["source"] == "张三 @了你 · 12-22 10:14"
    assert outer0["summary"] == "查看 4 条消息"
    assert outer0["news"] == [{"text": "张三: @你 看这个"}]

    inner0 = outer0["content"]
    assert "id" not in inner0[0]["data"]
    assert inner0[0]["data"]["content"] == [
        {"type": "text", "data": {"text": "[闪照]"}}
    ]
    assert inner0[1] == {"type": "node", "data": {"id": "-11"}}
    assert inner0[2]["data"]["content"] == [
        {"type": "text", "data": {"text": "视频在这[视频]"}}
    ]
    assert inner0[3] == {"type": "node", "data": {"id": "-13"}}
    assert plan.id_node_ids == [-11, -13, -20]


def test_outer_news_capped_at_four_lines() -> None:
    ts = int(datetime(2026, 12, 22, 10, 0, tzinfo=TZ).timestamp())
    windows = [
        MentionWindow(
            mention=make_msg(
                -i, int(OTHER_ID), [at_seg(USER_ID), text_seg(f" #{i}")], time=ts - i
            ),
            before=[],
            after=[],
            kind="direct",
        )
        for i in range(1, 7)
    ]
    plan = build_forward_plan(
        windows,
        target_user_id=USER_ID,
        nicknames={},
        tz=TZ,
        now=NOW,
    )
    assert len(plan.news) == 4
    assert plan.summary == "最近 6 次 @"
