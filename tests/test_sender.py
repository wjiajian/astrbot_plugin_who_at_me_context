"""Tests for who_at_me.sender: certainty checks, binary probing, rebuild, fallback, logging."""

from __future__ import annotations

import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from tests.conftest import (
    MockSnowLumaServer,
    at_seg,
    face_seg,
    image_seg,
    make_msg,
    text_seg,
)
from who_at_me.onebot import OneBotActionFailed
from who_at_me.search import MentionWindow
from who_at_me.sender import UncertainSendError, send_mention_forwards

GROUP_ID = 20001
USER_ID = "20001"
OTHER_ID = "30001"
TZ = ZoneInfo("Asia/Shanghai")
NOW = datetime(2026, 12, 22, 12, 0, tzinfo=TZ)


def _setup_two_windows(server: MockSnowLumaServer) -> list[MentionWindow]:
    ts = int(datetime(2026, 12, 22, 10, 14, tzinfo=TZ).timestamp())
    m1 = make_msg(
        -101, int(OTHER_ID), [image_seg("expired1.png")], time=ts - 20, card="张三"
    )
    m2 = make_msg(
        -102,
        int(OTHER_ID),
        [at_seg(USER_ID), text_seg(" 第一次")],
        time=ts - 10,
        card="张三",
    )
    m3 = make_msg(
        -103,
        int(OTHER_ID),
        [{"type": "record", "data": {"file": "v.amr"}}],
        time=ts - 5,
        card="李四",
    )
    m4 = make_msg(
        -104,
        int(OTHER_ID),
        [at_seg(USER_ID), text_seg(" 第二次")],
        time=ts,
        card="李四",
    )
    server.set_group_messages(GROUP_ID, [m1, m2, m3, m4])
    return [
        MentionWindow(mention=m4, before=[m2, m3], after=[], kind="direct"),
        MentionWindow(mention=m2, before=[m1], after=[m3], kind="direct"),
    ]


def _make_capture_logger() -> tuple[logging.Logger, list[logging.LogRecord]]:
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    log = logging.getLogger(f"test_sender_{id(records)}")
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.handlers = [_Capture()]
    return log, records


def test_uncertain_send_error_is_not_subclass_of_action_failed() -> None:
    assert not issubclass(UncertainSendError, OneBotActionFailed)


async def test_first_attempt_succeeds_and_records_id() -> None:
    server = MockSnowLumaServer()
    windows = _setup_two_windows(server)
    recorded: list[int] = []

    async def on_sent(mid: int) -> None:
        recorded.append(mid)

    res = await send_mention_forwards(
        client=server.make_client(),
        group_id=GROUP_ID,
        windows=windows,
        target_user_id=USER_ID,
        nicknames={},
        tz=TZ,
        now=NOW,
        on_sent=on_sent,
    )

    assert res.degraded is False
    assert res.failed_count == 0
    assert len(res.message_ids) == 1
    assert recorded == res.message_ids
    assert len(server.upload_calls) == 0
    assert len(server.sent_forwards) == 1


async def test_single_bad_node_binary_probed_rebuilt_and_logged() -> None:
    server = MockSnowLumaServer(bad_message_ids={-103}, probe_delay=0.005)
    windows = _setup_two_windows(server)
    log, records = _make_capture_logger()

    res = await send_mention_forwards(
        client=server.make_client(),
        group_id=GROUP_ID,
        windows=windows,
        target_user_id=USER_ID,
        nicknames={},
        tz=TZ,
        now=NOW,
        logger=log,
    )

    assert res.degraded is False
    assert res.failed_count == 0
    assert len(server.sent_forwards) == 1
    assert server.max_concurrent_probes <= 4

    # Both windows referenced -103; BOTH must now be replaced with [语音已失效].
    sent_outer = server.sent_forwards[0].messages
    w0_inner = sent_outer[0]["data"]["content"]
    w1_inner = sent_outer[1]["data"]["content"]
    assert w0_inner[1]["data"]["content"] == [
        {"type": "text", "data": {"text": "[语音已失效]"}}
    ]
    assert w1_inner[2]["data"]["content"] == [
        {"type": "text", "data": {"text": "[语音已失效]"}}
    ]
    assert w0_inner[0] == {"type": "node", "data": {"id": "-102"}}

    # Warning logs emitted for first failure + bad_ids found (no message content).
    messages = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    assert any(str(GROUP_ID) in m and "100" in m for m in messages)
    assert any("-103" in m for m in messages)
    assert all("第一次" not in m and "第二次" not in m for m in messages)


async def test_binary_search_request_count_scales_logarithmically() -> None:
    # 32 unique ID nodes:
    # - 0 bad nodes -> 1 upload call in binary probe (plus 0 on retcode=1400)
    # - 1 bad node -> 1 + 2*5 = 11 calls (far fewer than linear 32!)
    ts = int(datetime(2026, 12, 22, 10, 0, tzinfo=TZ).timestamp())
    all_msgs = [
        make_msg(-200 - i, int(OTHER_ID), [text_seg(f"m{i}")], time=ts + i)
        for i in range(32)
    ]
    all_msgs[15] = make_msg(
        -215, int(OTHER_ID), [at_seg(USER_ID), text_seg(" 艾特")], time=ts + 15
    )

    server = MockSnowLumaServer(bad_message_ids={-205}, probe_delay=0.002)
    server.set_group_messages(GROUP_ID, all_msgs)
    win = MentionWindow(
        mention=all_msgs[15],
        before=all_msgs[:15],
        after=all_msgs[16:],
        kind="direct",
    )

    res = await send_mention_forwards(
        client=server.make_client(),
        group_id=GROUP_ID,
        windows=[win],
        target_user_id=USER_ID,
        nicknames={},
        tz=TZ,
        now=NOW,
    )

    assert res.degraded is False
    # 1 recheck upload (because bad_message_ids raises retcode 100) + 11 binary-search calls = 12 << 32
    assert len(server.upload_calls) <= 12
    assert server.max_concurrent_probes <= 4


async def test_bad_face_with_result_id_rebuilt_as_pure_text_succeeds() -> None:
    ts = int(datetime(2026, 12, 22, 10, 14, tzinfo=TZ).timestamp())
    bad_face_msg = make_msg(
        -50,
        int(OTHER_ID),
        [at_seg(USER_ID), face_seg(14, resultId="1", large=True)],
        time=ts,
        card="张三",
    )
    server = MockSnowLumaServer(reject_face_result_id=True)
    server.set_group_messages(GROUP_ID, [bad_face_msg])
    win = MentionWindow(mention=bad_face_msg, before=[], after=[], kind="direct")

    res = await send_mention_forwards(
        client=server.make_client(),
        group_id=GROUP_ID,
        windows=[win],
        target_user_id=USER_ID,
        nicknames={USER_ID: "小明"},
        tz=TZ,
        now=NOW,
    )

    assert res.degraded is False
    assert len(server.sent_forwards) == 1
    inner = server.sent_forwards[0].messages[0]["data"]["content"]
    assert inner[0]["data"]["content"] == [
        {"type": "text", "data": {"text": "@小明[表情]"}}
    ]


async def test_qq_explicit_reject_skips_probe_and_degrades_directly() -> None:
    server = MockSnowLumaServer(reject_nested=True)
    windows = _setup_two_windows(server)
    recorded: list[int] = []

    async def on_sent(mid: int) -> None:
        recorded.append(mid)

    res = await send_mention_forwards(
        client=server.make_client(),
        group_id=GROUP_ID,
        windows=windows,
        target_user_id=USER_ID,
        nicknames={},
        tz=TZ,
        now=NOW,
        on_sent=on_sent,
    )

    # QQ explicit reject ("send group message rejected:") skips upload_forward_msg completely!
    assert len(server.upload_calls) == 0
    assert res.degraded is True
    assert res.failed_count == 0
    assert len(res.message_ids) == 2
    assert recorded == res.message_ids
    assert server.sent_forwards[0].source.startswith("李四 @了你")
    assert server.sent_forwards[1].source.startswith("张三 @了你")


async def test_degrade_partial_success_logs_warning() -> None:
    server = MockSnowLumaServer(reject_nested=True, fail_send_calls={3})
    windows = _setup_two_windows(server)
    log, records = _make_capture_logger()

    res = await send_mention_forwards(
        client=server.make_client(),
        group_id=GROUP_ID,
        windows=windows,
        target_user_id=USER_ID,
        nicknames={},
        tz=TZ,
        now=NOW,
        logger=log,
    )

    assert res.degraded is True
    assert res.failed_count == 1
    assert len(res.message_ids) == 1
    warnings = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    assert len(warnings) >= 2  # nested failure + degraded item failure


async def test_degrade_all_failed_raises() -> None:
    server = MockSnowLumaServer(reject_nested=True, fail_send_calls={2, 3})
    windows = _setup_two_windows(server)

    with pytest.raises(OneBotActionFailed):
        await send_mention_forwards(
            client=server.make_client(),
            group_id=GROUP_ID,
            windows=windows,
            target_user_id=USER_ID,
            nicknames={},
            tz=TZ,
            now=NOW,
        )


@pytest.mark.parametrize(
    "wording",
    [
        "send group message failed: no response",
        "failed to decode SendMessageResponse",
        "group message delivery was not confirmed: QQ returned no message receipt",
    ],
)
async def test_direct_uncertain_wording_does_not_recheck_or_retry(
    wording: str,
) -> None:
    server = MockSnowLumaServer(send_failure_modes={1: (100, wording)})
    windows = _setup_two_windows(server)

    with pytest.raises(UncertainSendError):
        await send_mention_forwards(
            client=server.make_client(),
            group_id=GROUP_ID,
            windows=windows,
            target_user_id=USER_ID,
            nicknames={},
            tz=TZ,
            now=NOW,
        )

    assert server._send_attempt == 1
    assert len(server.upload_calls) == 0
    assert len(server.sent_forwards) == 0


async def test_delivered_but_db_write_failed_rechecked_as_uncertain_no_retry() -> None:
    # Simulates QQ delivering the message, then finalizeSend failing on local DB write:
    # send_group_forward_msg returns retcode=100 ("sqlite busy"), while upload_forward_msg
    # succeeds -> MUST treat as UncertainSendError and NOT resend!
    server = MockSnowLumaServer(send_failure_modes={1: (100, "sqlite busy")})
    windows = _setup_two_windows(server)

    with pytest.raises(UncertainSendError):
        await send_mention_forwards(
            client=server.make_client(),
            group_id=GROUP_ID,
            windows=windows,
            target_user_id=USER_ID,
            nicknames={},
            tz=TZ,
            now=NOW,
        )

    assert server._send_attempt == 1
    assert len(server.upload_calls) == 1
    assert len(server.sent_forwards) == 0


async def test_recheck_network_error_is_uncertain_no_retry() -> None:
    server = MockSnowLumaServer(
        send_failure_modes={1: (100, "ambiguous error")},
        timeout_on_upload_call=1,
    )
    windows = _setup_two_windows(server)

    with pytest.raises(UncertainSendError):
        await send_mention_forwards(
            client=server.make_client(),
            group_id=GROUP_ID,
            windows=windows,
            target_user_id=USER_ID,
            nicknames={},
            tz=TZ,
            now=NOW,
        )

    assert server._send_attempt == 1
    assert len(server.sent_forwards) == 0


async def test_timeout_on_first_send_raises_uncertain_without_retry() -> None:
    server = MockSnowLumaServer(timeout_on_send_call=1)
    windows = _setup_two_windows(server)

    with pytest.raises(UncertainSendError):
        await send_mention_forwards(
            client=server.make_client(),
            group_id=GROUP_ID,
            windows=windows,
            target_user_id=USER_ID,
            nicknames={},
            tz=TZ,
            now=NOW,
        )

    assert len(server.upload_calls) == 0
    assert len(server.sent_forwards) == 0
    assert server._send_attempt == 1


async def test_uncertain_on_rebuild_retry_does_not_degrade() -> None:
    server = MockSnowLumaServer(
        bad_message_ids={-103},
        send_failure_modes={2: (100, "sqlite write failed after delivery")},
    )
    windows = _setup_two_windows(server)

    with pytest.raises(UncertainSendError):
        await send_mention_forwards(
            client=server.make_client(),
            group_id=GROUP_ID,
            windows=windows,
            target_user_id=USER_ID,
            nicknames={},
            tz=TZ,
            now=NOW,
        )

    assert server._send_attempt == 2
    assert len(server.sent_forwards) == 0


async def test_uncertain_during_degraded_send_stops_immediately() -> None:
    # Attempt 1: nested rejected by QQ -> degrade.
    # Attempt 2: flat item 1 succeeds.
    # Attempt 3: flat item 2 hits ambiguous DB error (upload succeeds -> uncertain).
    server = MockSnowLumaServer(
        reject_nested=True,
        send_failure_modes={3: (100, "sqlite write failed")},
    )
    windows = _setup_two_windows(server)

    with pytest.raises(UncertainSendError):
        await send_mention_forwards(
            client=server.make_client(),
            group_id=GROUP_ID,
            windows=windows,
            target_user_id=USER_ID,
            nicknames={},
            tz=TZ,
            now=NOW,
        )

    assert server._send_attempt == 3
    assert len(server.sent_forwards) == 1


async def test_probe_timeout_after_confirmed_not_sent_is_ordinary_error() -> None:
    # Stage 1 fails with retcode=1400 (bad face) -> confirmed NOT sent!
    # Then timeout during _locate_bad_id_nodes is an ordinary TimeoutError (NOT UncertainSendError).
    ts = int(datetime(2026, 12, 22, 10, 14, tzinfo=TZ).timestamp())
    m1 = make_msg(
        -101, int(OTHER_ID), [at_seg(USER_ID), face_seg(14, resultId="1")], time=ts
    )
    server = MockSnowLumaServer(timeout_on_probe_id=-101)
    server.set_group_messages(GROUP_ID, [m1])
    win = MentionWindow(mention=m1, before=[], after=[], kind="direct")

    with pytest.raises(TimeoutError) as exc_info:
        await send_mention_forwards(
            client=server.make_client(),
            group_id=GROUP_ID,
            windows=[win],
            target_user_id=USER_ID,
            nicknames={},
            tz=TZ,
            now=NOW,
        )
    assert not isinstance(exc_info.value, UncertainSendError)
    assert len(server.sent_forwards) == 0


async def test_on_sent_callback_error_does_not_fail_send() -> None:
    server = MockSnowLumaServer()
    windows = _setup_two_windows(server)

    async def broken_on_sent(_msg_id: int) -> None:
        raise RuntimeError("kv unavailable")

    res = await send_mention_forwards(
        client=server.make_client(),
        group_id=GROUP_ID,
        windows=windows,
        target_user_id=USER_ID,
        nicknames={},
        tz=TZ,
        now=NOW,
        on_sent=broken_on_sent,
    )

    assert res.failed_count == 0
    assert len(res.message_ids) == 1


async def test_simulator_fidelity_count_zero_and_strict_custom_segments() -> None:
    server = MockSnowLumaServer()
    server.set_group_messages(
        GROUP_ID,
        [make_msg(-i, int(OTHER_ID), [text_seg(f"m{i}")]) for i in range(1, 35)],
    )
    client = server.make_client()

    # count=0 behaves as default 20 in SnowLuma
    page = await client.get_group_msg_history(GROUP_ID, message_id=0, count=0)
    assert len(page) == 20

    # Unknown custom segment type rejected with retcode 1400
    with pytest.raises(OneBotActionFailed) as exc_info:
        await client.upload_forward_msg(
            GROUP_ID,
            [
                {
                    "type": "node",
                    "data": {
                        "user_id": "30001",
                        "nickname": "张三",
                        "content": [{"type": "bogus_seg", "data": {}}],
                    },
                }
            ],
        )
    assert exc_info.value.retcode == 1400

    # Invalid face with resultId rejected with retcode 1400
    with pytest.raises(OneBotActionFailed) as face_exc:
        await client.upload_forward_msg(
            GROUP_ID,
            [
                {
                    "type": "node",
                    "data": {
                        "user_id": "30001",
                        "nickname": "张三",
                        "content": [face_seg(14, resultId="1")],
                    },
                }
            ],
        )
    assert face_exc.value.retcode == 1400
