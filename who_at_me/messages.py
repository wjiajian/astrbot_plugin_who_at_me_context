"""Pure helpers for parsing, classifying, filtering, and textualizing OneBot messages."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any, Literal

COMMAND_NAME = "谁艾特我"
COMMAND_ALIASES: tuple[str, ...] = ("谁@我", "谁at我")
ALL_COMMAND_NAMES: tuple[str, ...] = (COMMAND_NAME, *COMMAND_ALIASES)

PROMPT_GROUP_ONLY = "请在群里使用这个指令"
PROMPT_SELF_ONLY = "只能查询自己被 @ 的记录"
PROMPT_COOLDOWN_TEMPLATE = "查询太频繁，请 {seconds} 秒后再试"
PROMPT_BUSY = "本群正在查询，请稍候"
PROMPT_SEARCHING = "正在翻聊天记录…"
PROMPT_NO_MENTIONS_TEMPLATE = "最近 {scanned} 条消息里没有人 @你"
PROMPT_QUERY_FAILED = "查询失败，请稍后再试"
PROMPT_SEND_UNCERTAIN = "结果可能已经发出，没看到的话请稍后再试"
PROMPT_PARTIAL_SEND_TEMPLATE = "有 {failed} 条记录未能发出"

_STATIC_PROMPTS = frozenset(
    {
        PROMPT_GROUP_ONLY,
        PROMPT_SELF_ONLY,
        PROMPT_BUSY,
        PROMPT_SEARCHING,
        PROMPT_QUERY_FAILED,
        PROMPT_SEND_UNCERTAIN,
    }
)


def _template_to_digit_regex(template: str, placeholder: str) -> re.Pattern[str]:
    token = f"{{{placeholder}}}"
    parts = template.split(token)
    pattern = r"\d+".join(re.escape(part) for part in parts)
    return re.compile(pattern)


_TEMPLATE_PROMPT_PATTERNS: tuple[re.Pattern[str], ...] = (
    _template_to_digit_regex(PROMPT_COOLDOWN_TEMPLATE, "seconds"),
    _template_to_digit_regex(PROMPT_NO_MENTIONS_TEMPLATE, "scanned"),
    _template_to_digit_regex(PROMPT_PARTIAL_SEND_TEMPLATE, "failed"),
)

FORWARDABLE_TYPES = frozenset(
    {
        "text",
        "at",
        "face",
        "image",
        "mface",
        "record",
        "reply",
        "json",
        "xml",
        "markdown",
    }
)

UNSUPPORTED_PLACEHOLDER = "[不支持的消息]"
_NEWLINE_RE = re.compile(r"[\r\n]+")

MentionKind = Literal["direct", "self", "reply", "all"]


def sanitize_single_line(text: str) -> str:
    """Replace line breaks with spaces and trim leading/trailing whitespace."""
    return _NEWLINE_RE.sub(" ", text).strip()


def parse_message_id(value: Any) -> int:
    """Parse a SnowLuma signed int32 message_id (negative allowed; 0 is invalid)."""
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0
        try:
            return int(text)
        except ValueError:
            return 0
    return 0


def parse_timestamp(value: Any) -> int:
    """Parse a positive Unix timestamp in seconds (uint32 range), or 0."""
    parsed = parse_message_id(value)
    if 0 < parsed < 0xFFFFFFFF:
        return parsed
    return 0


def parse_user_id_str(value: Any) -> str:
    """Normalize a QQ user ID into a non-empty string, or empty string if absent/0."""
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, int):
        return str(value) if value > 0 else ""
    text = str(value).strip()
    if not text or text == "0":
        return ""
    return text


def get_segments(msg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the normalized list of dict segments from a history message."""
    raw = msg.get("message")
    if not isinstance(raw, list):
        return []
    return [seg for seg in raw if isinstance(seg, dict)]


def _segment_type(seg: Mapping[str, Any]) -> str:
    return str(seg.get("type") or "").strip().lower()


def _segment_data(seg: Mapping[str, Any]) -> Mapping[str, Any]:
    data = seg.get("data")
    return data if isinstance(data, Mapping) else {}


def _sender_display_name_only(msg: Mapping[str, Any]) -> str:
    """Return sender's card or nickname (without falling back to QQ number)."""
    sender = msg.get("sender")
    if isinstance(sender, Mapping):
        card = str(sender.get("card") or "").strip()
        if card:
            return card
        nickname = str(sender.get("nickname") or "").strip()
        if nickname:
            return nickname
    return ""


def extract_sender_name(msg: Mapping[str, Any]) -> str:
    """Return sender display name: card > nickname > QQ number."""
    name = _sender_display_name_only(msg)
    if name:
        return name
    uid = parse_user_id_str(msg.get("user_id"))
    if uid:
        return uid
    sender = msg.get("sender")
    if isinstance(sender, Mapping):
        uid = parse_user_id_str(sender.get("user_id"))
        if uid:
            return uid
    return "未知用户"


def extract_sender_id(msg: Mapping[str, Any]) -> str:
    """Return normalized sender user_id from top-level or nested sender object."""
    uid = parse_user_id_str(msg.get("user_id"))
    if uid:
        return uid
    sender = msg.get("sender")
    if isinstance(sender, Mapping):
        return parse_user_id_str(sender.get("user_id"))
    return ""


def extract_reply_ids(msg: Mapping[str, Any]) -> list[int]:
    """Return deduplicated non-zero reply target message IDs in segment order."""
    result: list[int] = []
    seen: set[int] = set()
    for seg in get_segments(msg):
        if _segment_type(seg) != "reply":
            continue
        reply_id = parse_message_id(_segment_data(seg).get("id"))
        if reply_id != 0 and reply_id not in seen:
            seen.add(reply_id)
            result.append(reply_id)
    return result


def record_newest_nicknames(
    nicknames: dict[str, str],
    messages_oldest_to_newest: Sequence[Mapping[str, Any]],
) -> None:
    """Record the newest known card/nickname for each sender without overwriting newer ones."""
    for msg in reversed(messages_oldest_to_newest):
        uid = extract_sender_id(msg)
        if not uid or uid in nicknames:
            continue
        name = _sender_display_name_only(msg)
        if name:
            nicknames[uid] = name


def is_plugin_prompt_message(msg: Mapping[str, Any], bot_id: str) -> bool:
    """Return True if msg was sent by the bot and matches one of this plugin's prompt texts."""
    bot_id_str = parse_user_id_str(bot_id)
    if not bot_id_str:
        return False
    if extract_sender_id(msg) != bot_id_str:
        return False

    segments = get_segments(msg)
    if not segments:
        return False

    text_parts: list[str] = []
    for seg in segments:
        if _segment_type(seg) == "text":
            text_parts.append(str(_segment_data(seg).get("text") or ""))
        else:
            return False

    text = "".join(text_parts).strip()
    if not text:
        return False
    if text in _STATIC_PROMPTS:
        return True
    return any(pattern.fullmatch(text) for pattern in _TEMPLATE_PROMPT_PATTERNS)


def is_command_message(
    msg: Mapping[str, Any],
    bot_id: str,
    wake_prefixes: Sequence[str],
) -> bool:
    """Return True if msg would trigger this plugin's command under AstrBot.

    Mirrors AstrBot's `AiocqhttpAdapter._convert_handle_message_event` +
    `WakingCheckStage` + `CommandFilter`:
    - Reconstructs `message_str` in segment order (grouping consecutive `text`
      segments and stripping each group, omitting `at(all)` and the first
      `at(bot)`, and keeping every other `at` in place as a space-delimited token).
    - Checks configured non-empty `wake_prefixes` (blocked when the first
      converted component is an `at` to someone other than the bot or `all`),
      or waking via `@bot`.
    - Plain chat '谁艾特我' without a prefix and without `@bot` is NOT noise.
    """
    segments = get_segments(msg)
    if not segments:
        return False

    bot_id_str = parse_user_id_str(bot_id)
    has_at_bot = False
    first_at_self_processed = False
    first_comp_is_other_at = False
    has_first_comp = False
    parts: list[str] = []

    idx = 0
    while idx < len(segments):
        seg = segments[idx]
        seg_type = _segment_type(seg)

        if seg_type == "text":
            buf: list[str] = []
            while idx < len(segments) and _segment_type(segments[idx]) == "text":
                buf.append(str(_segment_data(segments[idx]).get("text") or ""))
                idx += 1
            current_text = "".join(buf).strip()
            if current_text:
                has_first_comp = True
                parts.append(current_text)
            continue

        idx += 1
        data = _segment_data(seg)
        if seg_type == "at":
            raw_qq = data.get("qq")
            qq = "" if raw_qq is None else str(raw_qq).strip()
            if not qq:
                continue
            if qq.lower() == "all":
                has_first_comp = True
                continue
            if not has_first_comp:
                has_first_comp = True
                if qq != bot_id_str:
                    first_comp_is_other_at = True
            if bot_id_str and qq == bot_id_str:
                has_at_bot = True
                if not first_at_self_processed:
                    first_at_self_processed = True
                    continue
            parts.append(f" @{qq} ")
        elif seg_type == "markdown":
            has_first_comp = True
            md_text = str(data.get("markdown") or data.get("content") or "")
            if md_text:
                parts.append(md_text)
        elif seg_type not in {"mface", "inline_keyboard"}:
            has_first_comp = True

    message_str = "".join(parts).strip()
    if not message_str:
        return False

    non_empty_prefixes = [p for p in wake_prefixes if isinstance(p, str) and p]

    is_wake = False
    for prefix in non_empty_prefixes:
        if message_str.startswith(prefix):
            if first_comp_is_other_at:
                break
            is_wake = True
            message_str = message_str[len(prefix) :].strip()
            break

    if not is_wake and has_at_bot:
        is_wake = True

    if not is_wake:
        return False

    normalized = re.sub(r"\s+", " ", message_str.strip())
    return any(
        normalized == cmd or normalized.startswith(f"{cmd} ")
        for cmd in ALL_COMMAND_NAMES
    )


def is_noise_message(
    msg: Mapping[str, Any],
    *,
    bot_id: str,
    wake_prefixes: Sequence[str],
    sent_forward_ids: AbstractSet[int],
) -> bool:
    """Return True if msg should be excluded from context and mention matching."""
    msg_id = parse_message_id(msg.get("message_id"))
    if msg_id != 0 and msg_id in sent_forward_ids:
        return True
    if is_plugin_prompt_message(msg, bot_id):
        return True
    return is_command_message(msg, bot_id, wake_prefixes)


def classify_mention(
    msg: Mapping[str, Any],
    *,
    target_user_id: str,
    bot_id: str,
    include_at_all: bool,
    include_bot_at: bool,
    reply_senders: Mapping[int, str] | None = None,
) -> MentionKind | None:
    """Classify whether msg mentions target_user_id.

    Priority: self / direct > reply > all.
    Self-replies and bot quote-replies do not count as `reply` mentions.
    """
    target_id = parse_user_id_str(target_user_id)
    if not target_id:
        return None

    sender_id = extract_sender_id(msg)
    bot_id_str = parse_user_id_str(bot_id)
    is_bot_sender = bool(bot_id_str) and sender_id == bot_id_str

    has_direct = False
    has_all = False
    if include_bot_at or not is_bot_sender:
        for seg in get_segments(msg):
            if _segment_type(seg) != "at":
                continue
            raw_qq = _segment_data(seg).get("qq")
            qq = "" if raw_qq is None else str(raw_qq).strip()
            if not qq:
                continue
            if qq == target_id:
                has_direct = True
            elif qq.lower() == "all":
                has_all = True

    if has_direct:
        return "self" if sender_id == target_id else "direct"

    if reply_senders and sender_id != target_id and not is_bot_sender:
        for reply_id in extract_reply_ids(msg):
            if reply_senders.get(reply_id) == target_id:
                return "reply"

    if has_all and include_at_all:
        return "all"
    return None


def _is_flash_image(seg: Mapping[str, Any]) -> bool:
    if _segment_type(seg) != "image":
        return False
    return str(_segment_data(seg).get("type") or "").strip().lower() == "flash"


def is_forwardable_by_id(msg: Mapping[str, Any]) -> bool:
    """Return True if SnowLuma can reliably forward this message by message_id."""
    if parse_message_id(msg.get("message_id")) == 0:
        return False

    raw = msg.get("message")
    if not isinstance(raw, list) or not raw:
        return False

    if not all(isinstance(seg, dict) for seg in raw):
        return False

    types = [_segment_type(seg) for seg in raw]
    if "video" in types:
        return len(raw) == 1

    has_non_empty_content = False
    for seg, seg_type in zip(raw, types, strict=True):
        if seg_type not in FORWARDABLE_TYPES:
            return False
        if seg_type == "image" and _is_flash_image(seg):
            return False
        if seg_type == "text":
            if str(_segment_data(seg).get("text") or ""):
                has_non_empty_content = True
        elif seg_type != "reply":
            has_non_empty_content = True

    return has_non_empty_content


def _sanitize_face_segment(seg: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build a minimal SnowLuma-safe face segment keeping only `id`."""
    data = _segment_data(seg)
    raw_id = data.get("id")
    if isinstance(raw_id, bool) or raw_id is None:
        return None
    try:
        face_id = int(str(raw_id).strip())
    except ValueError:
        return None
    if face_id < 0:
        return None
    return {"type": "face", "data": {"id": str(face_id)}}


def _render_at_text(
    data: Mapping[str, Any],
    nicknames: Mapping[str, str],
    *,
    target_user_id: str | None,
) -> str:
    raw_qq = data.get("qq")
    qq = "" if raw_qq is None else str(raw_qq).strip()
    if not qq:
        return UNSUPPORTED_PLACEHOLDER
    if qq.lower() == "all":
        return "@全体成员"
    if target_user_id and qq == target_user_id:
        return "@你"
    display = nicknames.get(qq) or qq
    return f"@{display}"


def _render_segment_to_text(
    seg: Mapping[str, Any],
    nicknames: Mapping[str, str],
    *,
    expired: bool,
    target_user_id: str | None,
) -> str:
    seg_type = _segment_type(seg)
    data = _segment_data(seg)

    if seg_type == "text":
        return str(data.get("text") or "")
    if seg_type == "at":
        return _render_at_text(data, nicknames, target_user_id=target_user_id)
    if seg_type == "face":
        return "[表情]"
    if seg_type == "image":
        if _is_flash_image(seg):
            return "[闪照]"
        return "[图片已失效]" if expired else "[图片]"
    if seg_type == "record":
        return "[语音已失效]" if expired else "[语音]"
    if seg_type == "video":
        return "[视频已失效]" if expired else "[视频]"
    if seg_type == "file":
        filename = str(
            data.get("name") or data.get("file") or data.get("file_name") or ""
        ).strip()
        return f"[文件] {filename}" if filename else "[文件]"
    if seg_type == "forward":
        return "[聊天记录]"
    if seg_type == "flash_file":
        title = str(data.get("title") or data.get("file_name") or "").strip()
        return f"[闪传文件] {title}" if title else "[闪传文件]"
    if seg_type == "poke":
        return "[戳一戳]"
    if seg_type == "reply":
        return ""
    return UNSUPPORTED_PLACEHOLDER


def render_custom_content(
    msg: Mapping[str, Any],
    nicknames: Mapping[str, str],
    *,
    expired: bool = False,
) -> list[dict[str, Any]]:
    """Render a message into OneBot segments suitable for a custom forward node.

    When `expired=False`, preserves `face` segments (keeping only `id`).
    When `expired=True` (probe-failed node rebuild), degrades everything—including
    `face`—to pure text so the rebuilt node cannot fail on segment metadata.
    """
    segments = get_segments(msg)
    out: list[dict[str, Any]] = []
    text_buf: list[str] = []

    def _flush_text() -> None:
        if not text_buf:
            return
        combined = "".join(text_buf)
        text_buf.clear()
        if combined:
            out.append({"type": "text", "data": {"text": combined}})

    for seg in segments:
        seg_type = _segment_type(seg)
        if seg_type == "face" and not expired:
            sanitized = _sanitize_face_segment(seg)
            if sanitized is not None:
                _flush_text()
                out.append(sanitized)
                continue
            text_buf.append("[表情]")
            continue

        piece = _render_segment_to_text(
            seg,
            nicknames,
            expired=expired,
            target_user_id=None,
        )
        if piece:
            text_buf.append(piece)

    _flush_text()

    has_visible = any(
        seg["type"] != "text" or bool(seg["data"]["text"].strip()) for seg in out
    )
    if not out or not has_visible:
        return [{"type": "text", "data": {"text": UNSUPPORTED_PLACEHOLDER}}]
    return out


def render_preview_text(
    msg: Mapping[str, Any],
    nicknames: Mapping[str, str],
    *,
    target_user_id: str,
    expired: bool = False,
) -> str:
    """Render a message into single-line plain text for forward preview news."""
    target_id = parse_user_id_str(target_user_id)
    parts: list[str] = []
    for seg in get_segments(msg):
        piece = _render_segment_to_text(
            seg,
            nicknames,
            expired=expired,
            target_user_id=target_id or None,
        )
        if piece:
            parts.append(piece)

    text = sanitize_single_line("".join(parts))
    return text or UNSUPPORTED_PLACEHOLDER


def render_preview_line(
    msg: Mapping[str, Any],
    nicknames: Mapping[str, str],
    *,
    target_user_id: str,
    max_length: int = 60,
) -> str:
    """Render `sender: <preview>` on one line, truncated to max_length chars."""
    sender = sanitize_single_line(extract_sender_name(msg)) or "未知用户"
    body = render_preview_text(msg, nicknames, target_user_id=target_user_id)
    line = f"{sender}: {body}"
    if len(line) <= max_length:
        return line
    if max_length <= 1:
        return line[:max_length]
    return f"{line[: max_length - 1]}…"
