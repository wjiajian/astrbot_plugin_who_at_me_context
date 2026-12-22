"""Tests for who_at_me.messages: mention/reply detection, noise filtering, forwardability, textualization."""

from __future__ import annotations

import pytest

import who_at_me.messages as messages_mod
from tests.conftest import at_seg, face_seg, image_seg, make_msg, reply_seg, text_seg
from who_at_me.messages import (
    PROMPT_BUSY,
    PROMPT_COOLDOWN_TEMPLATE,
    PROMPT_NO_MENTIONS_TEMPLATE,
    PROMPT_PARTIAL_SEND_TEMPLATE,
    PROMPT_QUERY_FAILED,
    PROMPT_SEARCHING,
    PROMPT_SEND_UNCERTAIN,
    classify_mention,
    is_command_message,
    is_forwardable_by_id,
    is_noise_message,
    is_plugin_prompt_message,
    render_custom_content,
    render_preview_line,
)

BOT_ID = "10000"
USER_ID = "20001"
OTHER_ID = "30001"


class TestClassifyMention:
    def test_direct_mention(self) -> None:
        msg = make_msg(-1, int(OTHER_ID), [at_seg(USER_ID), text_seg(" 看看这个")])
        assert (
            classify_mention(
                msg,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
            )
            == "direct"
        )

    def test_at_all(self) -> None:
        msg = make_msg(-2, int(OTHER_ID), [at_seg("all"), text_seg(" 开会")])
        assert (
            classify_mention(
                msg,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
            )
            == "all"
        )

    def test_bot_mention_and_self_mention(self) -> None:
        bot_msg = make_msg(-3, int(BOT_ID), [at_seg(USER_ID), text_seg(" 提醒")])
        assert (
            classify_mention(
                bot_msg,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
            )
            == "direct"
        )

        self_msg = make_msg(-4, int(USER_ID), [at_seg(USER_ID), text_seg(" 备忘")])
        assert (
            classify_mention(
                self_msg,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
            )
            == "self"
        )

    def test_reply_mentions_priority_and_exclusions(self) -> None:
        senders = {-100: USER_ID, -101: OTHER_ID}

        # Other user replies to target -> "reply"
        msg = make_msg(-5, int(OTHER_ID), [reply_seg(-100), text_seg("同意")])
        assert (
            classify_mention(
                msg,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
                reply_senders=senders,
            )
            == "reply"
        )

        # Reply to another user does not count
        msg_other = make_msg(-6, int(OTHER_ID), [reply_seg(-101), text_seg("嗯")])
        assert (
            classify_mention(
                msg_other,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
                reply_senders=senders,
            )
            is None
        )

        # Self-reply does not count
        msg_self = make_msg(-7, int(USER_ID), [reply_seg(-100), text_seg("补充")])
        assert (
            classify_mention(
                msg_self,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
                reply_senders=senders,
            )
            is None
        )

        # Bot quote-reply without @ does not count
        msg_bot_reply = make_msg(-8, int(BOT_ID), [reply_seg(-100), text_seg("好的")])
        assert (
            classify_mention(
                msg_bot_reply,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
                reply_senders=senders,
            )
            is None
        )

        # Bot reply WITH explicit @ counts as direct when include_bot_at=True
        msg_bot_at = make_msg(
            -9, int(BOT_ID), [reply_seg(-100), at_seg(USER_ID), text_seg(" 好的")]
        )
        assert (
            classify_mention(
                msg_bot_at,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
                reply_senders=senders,
            )
            == "direct"
        )

        # Priority: direct > reply > all
        msg_direct_reply = make_msg(
            -10, int(OTHER_ID), [reply_seg(-100), at_seg(USER_ID), text_seg(" 看")]
        )
        assert (
            classify_mention(
                msg_direct_reply,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
                reply_senders=senders,
            )
            == "direct"
        )

        msg_reply_all = make_msg(
            -11, int(OTHER_ID), [reply_seg(-100), at_seg("all"), text_seg(" 都看")]
        )
        assert (
            classify_mention(
                msg_reply_all,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
                reply_senders=senders,
            )
            == "reply"
        )

        # Multiple reply segments: any matching target hits
        msg_multi_reply = make_msg(
            -12, int(OTHER_ID), [reply_seg(-101), reply_seg(-100), text_seg(" 两个")]
        )
        assert (
            classify_mention(
                msg_multi_reply,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
                reply_senders=senders,
            )
            == "reply"
        )

    def test_multiple_ats_in_same_message_still_single_direct_hit(self) -> None:
        msg = make_msg(
            -6,
            int(OTHER_ID),
            [at_seg("all"), at_seg(USER_ID), text_seg(" "), at_seg(USER_ID)],
        )
        assert (
            classify_mention(
                msg,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=True,
                include_bot_at=True,
            )
            == "direct"
        )

    @pytest.mark.parametrize(
        ("include_at_all", "include_bot_at", "sender", "target_at", "expected"),
        [
            (True, True, OTHER_ID, USER_ID, "direct"),
            (True, True, OTHER_ID, "all", "all"),
            (True, True, BOT_ID, USER_ID, "direct"),
            (True, True, BOT_ID, "all", "all"),
            (False, True, OTHER_ID, USER_ID, "direct"),
            (False, True, OTHER_ID, "all", None),
            (False, True, BOT_ID, USER_ID, "direct"),
            (False, True, BOT_ID, "all", None),
            (True, False, OTHER_ID, USER_ID, "direct"),
            (True, False, OTHER_ID, "all", "all"),
            (True, False, BOT_ID, USER_ID, None),
            (True, False, BOT_ID, "all", None),
            (False, False, OTHER_ID, USER_ID, "direct"),
            (False, False, OTHER_ID, "all", None),
            (False, False, BOT_ID, USER_ID, None),
            (False, False, BOT_ID, "all", None),
        ],
    )
    def test_switch_combinations(
        self,
        include_at_all: bool,
        include_bot_at: bool,
        sender: str,
        target_at: str,
        expected: str | None,
    ) -> None:
        msg = make_msg(-10, int(sender), [at_seg(target_at), text_seg(" hi")])
        assert (
            classify_mention(
                msg,
                target_user_id=USER_ID,
                bot_id=BOT_ID,
                include_at_all=include_at_all,
                include_bot_at=include_bot_at,
            )
            == expected
        )


class TestNoiseFiltering:
    @pytest.mark.parametrize(
        "text",
        ["/谁艾特我", "/谁@我", "/谁at我", "/谁艾特我 张三", "!谁艾特我"],
    )
    def test_prefixed_commands_are_noise(self, text: str) -> None:
        msg = make_msg(-1, int(USER_ID), [text_seg(text)])
        assert is_command_message(msg, BOT_ID, ["/", "!"]) is True

    @pytest.mark.parametrize(
        ("segments", "prefixes", "expected"),
        [
            # Regression: reply/face/image + @user + " /谁艾特我" is NOT a command
            ([reply_seg(-100), at_seg(USER_ID), text_seg(" /谁艾特我")], ["/"], False),
            ([face_seg(14), at_seg(USER_ID), text_seg(" /谁艾特我")], ["/"], False),
            (
                [image_seg("a.png"), at_seg(USER_ID), text_seg(" /谁艾特我")],
                ["/"],
                False,
            ),
            # Regression: @user before command text with @bot elsewhere is NOT a command
            ([at_seg(USER_ID), text_seg(" 谁艾特我 "), at_seg(BOT_ID)], ["/"], False),
            ([at_seg(BOT_ID), at_seg(USER_ID), text_seg(" 谁艾特我")], ["/"], False),
            ([at_seg(USER_ID), at_seg(BOT_ID), text_seg(" /谁艾特我")], ["/"], False),
            # Regression: "/谁艾特我" + @user + "看看" (no spaces) IS a command
            ([text_seg("/谁艾特我"), at_seg(USER_ID), text_seg("看看")], ["/"], True),
            ([text_seg("/谁艾特我"), at_seg(USER_ID)], ["/"], True),
            # Prefix + leading reply/face/image/at(all) IS a command
            ([reply_seg(-100), text_seg(" /谁艾特我")], ["/"], True),
            ([face_seg(14), text_seg(" /谁艾特我")], ["/"], True),
            ([image_seg("a.png"), text_seg(" /谁艾特我")], ["/"], True),
            ([at_seg("all"), text_seg(" /谁艾特我")], ["/"], True),
            # @all without prefix is NOT a command
            ([at_seg("all"), text_seg(" 谁艾特我")], ["/"], False),
            # @bot at front or end
            ([at_seg(BOT_ID), text_seg(" 谁@我")], ["/"], True),
            ([at_seg(BOT_ID), text_seg(" /谁at我")], ["/"], True),
            ([at_seg(BOT_ID), text_seg(" /谁at我")], ["!"], False),
            ([text_seg("谁艾特我"), at_seg(BOT_ID)], ["/"], True),
            ([at_seg(BOT_ID), text_seg(" 谁艾特我 "), at_seg(USER_ID)], ["/"], True),
            ([at_seg(BOT_ID), at_seg(BOT_ID), text_seg(" 谁艾特我")], ["/"], False),
            # Plain chat is NOT a command even if wake_prefixes includes empty string
            ([text_seg("谁艾特我")], ["/"], False),
            ([text_seg("谁艾特我")], ["", "/"], False),
            ([text_seg("/谁艾特我呀")], ["/"], False),
            ([at_seg(USER_ID), text_seg(" /谁艾特我")], ["/"], False),
        ],
    )
    def test_command_message_matches_astrbot_semantics(
        self,
        segments: list[dict],
        prefixes: list[str],
        expected: bool,
    ) -> None:
        msg = make_msg(-20, int(OTHER_ID), segments)
        assert is_command_message(msg, BOT_ID, prefixes) is expected

    def test_bot_prompts_including_uncertain_and_sent_forwards_are_noise(self) -> None:
        prompts = [
            PROMPT_BUSY,
            PROMPT_SEARCHING,
            PROMPT_QUERY_FAILED,
            PROMPT_SEND_UNCERTAIN,
            PROMPT_COOLDOWN_TEMPLATE.format(seconds=12),
            PROMPT_NO_MENTIONS_TEMPLATE.format(scanned=1000),
            PROMPT_PARTIAL_SEND_TEMPLATE.format(failed=2),
        ]
        for idx, text in enumerate(prompts, start=1):
            bot_msg = make_msg(-100 - idx, int(BOT_ID), [text_seg(text)])
            assert is_plugin_prompt_message(bot_msg, BOT_ID) is True
            user_msg = make_msg(-200 - idx, int(OTHER_ID), [text_seg(text)])
            assert is_plugin_prompt_message(user_msg, BOT_ID) is False

        fwd_msg = make_msg(
            -777, int(BOT_ID), [{"type": "forward", "data": {"id": "f1"}}]
        )
        assert (
            is_noise_message(
                fwd_msg,
                bot_id=BOT_ID,
                wake_prefixes=["/"],
                sent_forward_ids={-777},
            )
            is True
        )


class TestForwardabilityAndTextualization:
    def test_forwardable_types_and_restrictions(self) -> None:
        assert is_forwardable_by_id(make_msg(-1, 1, [text_seg("hi")])) is True
        assert (
            is_forwardable_by_id(
                make_msg(-2, 1, [{"type": "video", "data": {"file": "a.mp4"}}])
            )
            is True
        )
        assert (
            is_forwardable_by_id(
                make_msg(
                    -3,
                    1,
                    [text_seg("看视频"), {"type": "video", "data": {"file": "a.mp4"}}],
                )
            )
            is False
        )
        assert (
            is_forwardable_by_id(make_msg(-4, 1, [image_seg("x.jpg", flash=True)]))
            is False
        )
        assert is_forwardable_by_id(make_msg(-5, 1, [image_seg("x.jpg")])) is True
        for bad_seg in (
            {"type": "file", "data": {"name": "a.pdf"}},
            {"type": "forward", "data": {"id": "fwd1"}},
            {"type": "poke", "data": {"type": 1}},
            {"type": "flash_file", "data": {"title": "大文件"}},
            {"type": "inline_keyboard", "data": {"rows": []}},
        ):
            assert is_forwardable_by_id(make_msg(-6, 1, [bad_seg])) is False

    def test_custom_content_keeps_only_face_id_and_degrades_on_expired(self) -> None:
        nicknames = {USER_ID: "小明"}
        msg = make_msg(
            -10,
            int(OTHER_ID),
            [
                reply_seg(-1),
                at_seg(USER_ID),
                text_seg(" 看 "),
                face_seg(14, resultId="1", large=True),
                image_seg("a.png", flash=True),
                {"type": "file", "data": {"name": "报告.pdf"}},
                {"type": "forward", "data": {"id": "abc"}},
                {"type": "flash_file", "data": {"title": "安装包"}},
                {"type": "poke", "data": {"type": 1}},
            ],
        )
        # Normal custom node: keeps face with ONLY `id` (strips resultId and large)
        content = render_custom_content(msg, nicknames, expired=False)
        assert content == [
            {"type": "text", "data": {"text": "@小明 看 "}},
            {"type": "face", "data": {"id": "14"}},
            {
                "type": "text",
                "data": {
                    "text": "[闪照][文件] 报告.pdf[聊天记录][闪传文件] 安装包[戳一戳]"
                },
            },
        ]

        # Probe-failed rebuild (expired=True): degrades face to pure text `[表情]`
        expired_content = render_custom_content(msg, nicknames, expired=True)
        assert expired_content == [
            {
                "type": "text",
                "data": {
                    "text": "@小明 看 [表情][闪照][文件] 报告.pdf[聊天记录][闪传文件] 安装包[戳一戳]"
                },
            }
        ]

    def test_expired_media_placeholders(self) -> None:
        msg = make_msg(
            -11,
            int(OTHER_ID),
            [
                image_seg("old.png"),
                {"type": "record", "data": {"file": "a.amr"}},
                {"type": "video", "data": {"file": "v.mp4"}},
            ],
        )
        content = render_custom_content(msg, {}, expired=True)
        assert content == [
            {"type": "text", "data": {"text": "[图片已失效][语音已失效][视频已失效]"}}
        ]

    def test_reply_only_or_unknown_falls_back_to_unsupported(self) -> None:
        msg = make_msg(-12, int(OTHER_ID), [reply_seg(-1)])
        assert render_custom_content(msg, {}) == [
            {"type": "text", "data": {"text": "[不支持的消息]"}}
        ]

    def test_preview_line_at_you_newline_and_truncation(self) -> None:
        msg = make_msg(
            -13,
            int(OTHER_ID),
            [
                at_seg(USER_ID),
                text_seg(" 第一行\n第二行 "),
                face_seg(1),
                text_seg(" " + "很长的内容" * 20),
            ],
            card="张三",
        )
        line = render_preview_line(msg, {USER_ID: "小明"}, target_user_id=USER_ID)
        assert "\n" not in line
        assert line.startswith("张三: @你 第一行 第二行 [表情] ")
        assert len(line) == 60
        assert line.endswith("…")

    def test_unused_build_nickname_map_removed(self) -> None:
        assert not hasattr(messages_mod, "build_nickname_map")
