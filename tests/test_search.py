"""Tests for who_at_me.search: pagination, dedup, stop rules, extra context page, reply resolution."""

from __future__ import annotations

import pytest

from tests.conftest import MockSnowLumaServer, at_seg, make_msg, reply_seg, text_seg
from who_at_me.config import Settings
from who_at_me.messages import PROMPT_SEARCHING
from who_at_me.search import search_mentions

GROUP_ID = 20001
BOT_ID = "10000"
USER_ID = "20001"
OTHER_ID = "30001"


async def test_cross_page_context_negative_ids_and_anchor_dedup() -> None:
    server = MockSnowLumaServer()
    msgs = []
    for i in range(250):
        msg_id = -1000 - (250 - i)
        if i == 150:
            segs = [at_seg(USER_ID), text_seg(" 边界艾特")]
        else:
            segs = [text_seg(f"msg-{i}")]
        msgs.append(make_msg(msg_id, int(OTHER_ID), segs, time=1766360000 + i))
    trigger_id = -500
    msgs.append(
        make_msg(trigger_id, int(USER_ID), [text_seg("/谁艾特我")], time=1766370000)
    )
    server.set_group_messages(GROUP_ID, msgs)

    settings = Settings(mention_count=1, context_size=5, scan_limit=1000)
    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=trigger_id,
        settings=settings,
    )

    assert len(result.windows) == 1
    win = result.windows[0]
    assert win.kind == "direct"
    assert win.mention["message_id"] == -1100
    assert [m["message_id"] for m in win.before] == [-1105, -1104, -1103, -1102, -1101]
    assert [m["message_id"] for m in win.after] == [-1099, -1098, -1097, -1096, -1095]
    all_window_ids = [m["message_id"] for m in (*win.before, win.mention, *win.after)]
    assert trigger_id not in all_window_ids
    assert len(set(all_window_ids)) == len(all_window_ids)
    assert result.scanned == 198
    assert len(server.history_calls) == 2


async def test_short_page_does_not_stop_early() -> None:
    server = MockSnowLumaServer(short_page_counts=[15, 10, None])
    msgs = [
        make_msg(-100 - (50 - i), int(OTHER_ID), [text_seg(f"m{i}")]) for i in range(50)
    ]
    msgs[10] = make_msg(-140, int(OTHER_ID), [at_seg(USER_ID), text_seg(" 找你")])
    trigger_id = -1
    msgs.append(make_msg(trigger_id, int(USER_ID), [text_seg("/谁艾特我")]))
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=trigger_id,
        settings=Settings(mention_count=1, context_size=3, scan_limit=200),
    )

    assert len(result.windows) == 1
    assert result.windows[0].mention["message_id"] == -140
    assert len(result.windows[0].before) == 3
    assert len(server.history_calls) >= 3


async def test_unknown_first_anchor_retries_with_zero_and_stops_on_no_new_msgs() -> (
    None
):
    server = MockSnowLumaServer(unknown_anchors={-999})
    msgs = [
        make_msg(-30, int(OTHER_ID), [text_seg("a")]),
        make_msg(-20, int(OTHER_ID), [at_seg(USER_ID), text_seg(" hi")]),
        make_msg(-10, int(OTHER_ID), [text_seg("b")]),
    ]
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=-999,
        settings=Settings(mention_count=3, context_size=5, scan_limit=200),
    )

    assert server.history_calls[0].message_id == -999
    assert server.history_calls[1].message_id == 0
    assert len(result.windows) == 1
    assert [m["message_id"] for m in result.windows[0].before] == [-30]
    assert [m["message_id"] for m in result.windows[0].after] == [-10]
    assert result.scanned == 3


async def test_scan_limit_boundary_and_extra_context_page_does_not_alter_hits() -> None:
    server = MockSnowLumaServer()
    msgs = [
        make_msg(-5000 + i, int(OTHER_ID), [text_seg(f"msg-{i}")]) for i in range(260)
    ]
    # Target of an unknown reply sits inside the extra context page (index 54).
    msgs[54] = make_msg(-5000 + 54, int(USER_ID), [text_seg("我的旧消息")])
    # Extra-page mention must be ignored.
    msgs[55] = make_msg(
        -5000 + 55, int(OTHER_ID), [at_seg(USER_ID), text_seg(" 额外页里的@")]
    )
    # Boundary mention inside main scan.
    msgs[61] = make_msg(
        -5000 + 61, int(OTHER_ID), [at_seg(USER_ID), text_seg(" 边界上的@")]
    )
    # Reply to index 54 (not in get_msg) inside main scan -> remains unknown at scan_limit,
    # and extra context page MUST NOT promote it into a hit!
    msgs[250] = make_msg(
        -5000 + 250, int(OTHER_ID), [reply_seg(-5000 + 54), text_seg(" 回复旧消息")]
    )
    server.missing_in_get_msg.add(-5000 + 54)
    trigger_id = -1
    msgs.append(make_msg(trigger_id, int(USER_ID), [text_seg("/谁艾特我")]))
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=trigger_id,
        settings=Settings(mention_count=3, context_size=5, scan_limit=200),
    )

    assert result.scanned == 200
    assert len(result.windows) == 1
    win = result.windows[0]
    assert win.mention["message_id"] == -5000 + 61
    assert [m["message_id"] for m in win.before] == [-5000 + i for i in range(56, 61)]
    assert [m["message_id"] for m in win.after] == [-5000 + i for i in range(62, 67)]
    assert len(server.history_calls) == 4
    assert server.history_calls[2].count == 3


async def test_context_zero_and_overlapping_mentions_not_merged() -> None:
    server = MockSnowLumaServer()
    msgs = [
        make_msg(-10, int(OTHER_ID), [text_seg("before")]),
        make_msg(-9, int(OTHER_ID), [at_seg(USER_ID), text_seg(" first")]),
        make_msg(-8, int(OTHER_ID), [at_seg(USER_ID), text_seg(" second")]),
        make_msg(-7, int(OTHER_ID), [text_seg("after")]),
        make_msg(-1, int(USER_ID), [text_seg("/谁艾特我")]),
    ]
    server.set_group_messages(GROUP_ID, msgs)

    res_overlap = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=-1,
        settings=Settings(mention_count=3, context_size=2, scan_limit=200),
    )
    assert [w.mention["message_id"] for w in res_overlap.windows] == [-8, -9]
    assert [m["message_id"] for m in res_overlap.windows[0].before] == [-10, -9]
    assert [m["message_id"] for m in res_overlap.windows[0].after] == [-7]
    assert [m["message_id"] for m in res_overlap.windows[1].before] == [-10]
    assert [m["message_id"] for m in res_overlap.windows[1].after] == [-8, -7]

    res_zero = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=-1,
        settings=Settings(mention_count=3, context_size=0, scan_limit=200),
    )
    assert [w.mention["message_id"] for w in res_zero.windows] == [-8, -9]
    assert all(w.before == [] and w.after == [] for w in res_zero.windows)


async def test_noise_excluded_from_context_and_plain_chat_preserved() -> None:
    server = MockSnowLumaServer()
    msgs = [
        make_msg(-20, int(OTHER_ID), [text_seg("普通前文")]),
        make_msg(-19, int(USER_ID), [text_seg("/谁艾特我")]),
        make_msg(-18, int(BOT_ID), [text_seg(PROMPT_SEARCHING)]),
        make_msg(-17, int(BOT_ID), [{"type": "forward", "data": {"id": "f"}}]),
        make_msg(-16, int(OTHER_ID), [text_seg("谁艾特我")]),
        make_msg(-15, int(OTHER_ID), [at_seg(USER_ID), text_seg(" 喊你")]),
        make_msg(-14, int(OTHER_ID), [text_seg("/谁@我")]),
        make_msg(-13, int(OTHER_ID), [text_seg("普通后文")]),
        make_msg(-1, int(USER_ID), [text_seg("/谁艾特我")]),
    ]
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=-1,
        settings=Settings(mention_count=3, context_size=2, scan_limit=200),
        sent_forward_ids={-17},
    )

    assert len(result.windows) == 1
    win = result.windows[0]
    assert [m["message_id"] for m in win.before] == [-20, -16]
    assert [m["message_id"] for m in win.after] == [-13]


async def test_reply_target_in_same_page_and_noise_message_uses_zero_get_msg() -> None:
    server = MockSnowLumaServer()
    msgs = [
        make_msg(-30, int(USER_ID), [text_seg("/谁艾特我")]),  # noise cmd by USER
        make_msg(-25, int(USER_ID), [text_seg("我的普通消息")]),
        make_msg(-24, int(OTHER_ID), [text_seg("别人的消息")]),
        make_msg(-23, int(OTHER_ID), [reply_seg(-25), text_seg(" 回复你")]),
        make_msg(-22, int(OTHER_ID), [reply_seg(-30), text_seg(" 回复你的指令")]),
        make_msg(-21, int(OTHER_ID), [reply_seg(-24), text_seg(" 回复别人")]),
        make_msg(-20, int(USER_ID), [reply_seg(-25), text_seg(" 回复自己")]),
        make_msg(-19, int(BOT_ID), [reply_seg(-25), text_seg(" 机器人引用")]),
        make_msg(-1, int(USER_ID), [text_seg("/谁艾特我")]),
    ]
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=-1,
        settings=Settings(mention_count=5, context_size=1, scan_limit=200),
    )

    assert server.get_msg_calls == []
    assert [(w.mention["message_id"], w.kind) for w in result.windows] == [
        (-22, "reply"),
        (-23, "reply"),
    ]


async def test_reply_resolved_via_get_msg_not_missed_by_early_stop() -> None:
    server = MockSnowLumaServer()
    # Target message -9999 is not in group history pages, only in SnowLuma local store.
    server.extra_stored_messages[-9999] = make_msg(
        -9999, int(USER_ID), [text_seg("很久以前的问题")], group_id=GROUP_ID
    )
    # Page 1 already has 2 older @ mentions with full context_size=2 before them,
    # PLUS a newer reply to -9999! Must resolve via get_msg before stopping.
    msgs = [
        make_msg(-10, int(OTHER_ID), [text_seg("bg1")]),
        make_msg(-9, int(OTHER_ID), [text_seg("bg2")]),
        make_msg(-8, int(OTHER_ID), [at_seg(USER_ID), text_seg(" 老@1")]),
        make_msg(-7, int(OTHER_ID), [at_seg(USER_ID), text_seg(" 老@2")]),
        make_msg(-6, int(OTHER_ID), [reply_seg(-9999), text_seg(" 最新回复")]),
        make_msg(-1, int(USER_ID), [text_seg("/谁艾特我")]),
    ]
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=-1,
        settings=Settings(mention_count=2, context_size=2, scan_limit=200),
    )

    assert server.get_msg_calls == [-9999]
    assert [(w.mention["message_id"], w.kind) for w in result.windows] == [
        (-6, "reply"),
        (-7, "direct"),
    ]


async def test_reply_target_in_older_page_found_via_extra_reply_pages() -> None:
    server = MockSnowLumaServer()
    # Create 150 messages so Page 1 (99 new) has 2 older @s + 1 newer reply whose
    # target sits on Page 2 AND is missing from get_msg local store.
    msgs = [make_msg(-500 + i, int(OTHER_ID), [text_seg(f"m{i}")]) for i in range(150)]
    target_id_msg = -500 + 20  # On Page 2!
    msgs[20] = make_msg(target_id_msg, int(USER_ID), [text_seg("旧提问")])
    server.missing_in_get_msg.add(target_id_msg)

    # On Page 1 (indices 51..149):
    msgs[80] = make_msg(-500 + 80, int(OTHER_ID), [at_seg(USER_ID), text_seg(" @1")])
    msgs[90] = make_msg(-500 + 90, int(OTHER_ID), [at_seg(USER_ID), text_seg(" @2")])
    msgs[140] = make_msg(
        -500 + 140, int(OTHER_ID), [reply_seg(target_id_msg), text_seg(" 回复你")]
    )
    trigger_id = -1
    msgs.append(make_msg(trigger_id, int(USER_ID), [text_seg("/谁艾特我")]))
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=trigger_id,
        settings=Settings(mention_count=2, context_size=2, scan_limit=500),
    )

    # get_msg missed once and was NOT retried on Page 2; Page 2 resolved it!
    assert server.get_msg_calls == [target_id_msg]
    assert len(server.history_calls) == 2
    assert [(w.mention["message_id"], w.kind) for w in result.windows] == [
        (-500 + 140, "reply"),
        (-500 + 90, "direct"),
    ]


async def test_unknown_reply_caps_extra_pages_at_two() -> None:
    server = MockSnowLumaServer()
    msgs = [make_msg(-1000 + i, int(OTHER_ID), [text_seg(f"m{i}")]) for i in range(400)]
    # Page 1 (indices 301..399) has 2 @s with full context + 1 newer reply to unknown -77777
    msgs[320] = make_msg(-1000 + 320, int(OTHER_ID), [at_seg(USER_ID), text_seg(" @1")])
    msgs[330] = make_msg(-1000 + 330, int(OTHER_ID), [at_seg(USER_ID), text_seg(" @2")])
    msgs[390] = make_msg(
        -1000 + 390, int(OTHER_ID), [reply_seg(-77777), text_seg(" 神秘回复")]
    )
    trigger_id = -1
    msgs.append(make_msg(trigger_id, int(USER_ID), [text_seg("/谁艾特我")]))
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=trigger_id,
        settings=Settings(mention_count=2, context_size=2, scan_limit=1000),
    )

    # 1 base page + at most 2 extra pages = 3 total history pages.
    assert len(server.history_calls) == 3
    assert server.get_msg_calls == [-77777]
    assert [(w.mention["message_id"], w.kind) for w in result.windows] == [
        (-1000 + 330, "direct"),
        (-1000 + 320, "direct"),
    ]


async def test_get_msg_dedup_concurrency_and_validation() -> None:
    server = MockSnowLumaServer(get_msg_delay=0.01)
    # 6 distinct external targets:
    # -9001: valid group match -> hit
    # -9002: wrong group -> stays unknown (not hit)
    # -9003: private message -> stays unknown (not hit)
    # -9004: user_id == 0 -> stays unknown (not hit)
    # -9005: valid group other user -> not hit
    # -9006: missing (ActionFailed) -> stays unknown
    server.extra_stored_messages[-9001] = make_msg(
        -9001, int(USER_ID), [text_seg("ok")], group_id=GROUP_ID
    )
    server.extra_stored_messages[-9002] = make_msg(
        -9002, int(USER_ID), [text_seg("wrong group")], group_id=99999
    )
    server.extra_stored_messages[-9003] = {
        "message_id": -9003,
        "message_type": "private",
        "user_id": int(USER_ID),
        "message": [text_seg("dm")],
    }
    server.extra_stored_messages[-9004] = {
        "message_id": -9004,
        "message_type": "group",
        "group_id": GROUP_ID,
        "user_id": 0,
        "message": [text_seg("unknown sender")],
    }
    server.extra_stored_messages[-9005] = make_msg(
        -9005, int(OTHER_ID), [text_seg("other")], group_id=GROUP_ID
    )

    msgs = [
        make_msg(-20, int(OTHER_ID), [reply_seg(-9001), text_seg(" r1a")]),
        make_msg(
            -19, int(OTHER_ID), [reply_seg(-9001), text_seg(" r1b")]
        ),  # dup target
        make_msg(-18, int(OTHER_ID), [reply_seg(-9002), text_seg(" r2")]),
        make_msg(-17, int(OTHER_ID), [reply_seg(-9003), text_seg(" r3")]),
        make_msg(-16, int(OTHER_ID), [reply_seg(-9004), text_seg(" r4")]),
        make_msg(-15, int(OTHER_ID), [reply_seg(-9005), text_seg(" r5")]),
        make_msg(-14, int(OTHER_ID), [reply_seg(-9006), text_seg(" r6")]),
        make_msg(-1, int(USER_ID), [text_seg("/谁艾特我")]),
    ]
    server.set_group_messages(GROUP_ID, msgs)

    result = await search_mentions(
        client=server.make_client(),
        group_id=GROUP_ID,
        target_user_id=USER_ID,
        bot_id=BOT_ID,
        trigger_message_id=-1,
        settings=Settings(mention_count=5, context_size=0, scan_limit=200),
    )

    # Deduplicated: 6 unique target IDs, -9001 fetched only once.
    assert sorted(server.get_msg_calls) == [-9006, -9005, -9004, -9003, -9002, -9001]
    assert server.max_concurrent_get_msg <= 4
    assert [(w.mention["message_id"], w.kind) for w in result.windows] == [
        (-19, "reply"),
        (-20, "reply"),
    ]


async def test_get_msg_network_error_propagates() -> None:
    server = MockSnowLumaServer(get_msg_error=ConnectionError("socket closed"))
    msgs = [
        make_msg(-10, int(OTHER_ID), [reply_seg(-999), text_seg(" hi")]),
        make_msg(-1, int(USER_ID), [text_seg("/谁艾特我")]),
    ]
    server.set_group_messages(GROUP_ID, msgs)

    with pytest.raises(ConnectionError):
        await search_mentions(
            client=server.make_client(),
            group_id=GROUP_ID,
            target_user_id=USER_ID,
            bot_id=BOT_ID,
            trigger_message_id=-1,
            settings=Settings(mention_count=3, context_size=1, scan_limit=200),
        )
