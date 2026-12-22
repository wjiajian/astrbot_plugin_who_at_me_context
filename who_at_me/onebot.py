"""Thin wrapper around the four OneBot v11 actions used on SnowLuma v2.4.2."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from .messages import parse_message_id


class OneBotActionFailed(Exception):
    """Raised when the OneBot server explicitly rejects an action (ActionFailed)."""

    def __init__(
        self,
        message: str = "",
        *,
        retcode: int | None = None,
        wording: str = "",
    ) -> None:
        self.retcode = retcode
        self.wording = wording
        super().__init__(message or wording or f"ActionFailed(retcode={retcode})")


def _extract_action_failed_info(exc: BaseException) -> tuple[int | None, str]:
    result = getattr(exc, "result", None)
    if isinstance(result, Mapping):
        raw_retcode = result.get("retcode")
        retcode = (
            raw_retcode
            if isinstance(raw_retcode, int) and not isinstance(raw_retcode, bool)
            else None
        )
        wording = str(result.get("wording") or result.get("message") or "").strip()
        return retcode, wording

    raw_retcode = getattr(exc, "retcode", None)
    retcode = (
        raw_retcode
        if isinstance(raw_retcode, int) and not isinstance(raw_retcode, bool)
        else None
    )
    wording = str(getattr(exc, "wording", "") or "").strip()
    return retcode, wording


CallActionFn = Callable[..., Awaitable[Any]]


class OneBotClient:
    """Minimal adapter over aiocqhttp's `bot.call_action` with multi-account routing."""

    def __init__(
        self,
        call_action: CallActionFn,
        *,
        self_id: int | str | None = None,
        action_failed_types: tuple[type[BaseException], ...] = (),
    ) -> None:
        self._call_action = call_action
        self._self_id = self_id
        self._action_failed_types = (OneBotActionFailed, *action_failed_types)

    async def _call(self, action: str, **params: Any) -> Any:
        if self._self_id:
            params["self_id"] = self._self_id
        try:
            return await self._call_action(action, **params)
        except self._action_failed_types as exc:
            if isinstance(exc, OneBotActionFailed):
                raise
            retcode, wording = _extract_action_failed_info(exc)
            raise OneBotActionFailed(
                str(exc),
                retcode=retcode,
                wording=wording,
            ) from exc

    async def get_group_msg_history(
        self,
        group_id: int,
        *,
        message_id: int = 0,
        count: int = 100,
        reverse_order: bool = True,
    ) -> list[dict[str, Any]]:
        result = await self._call(
            "get_group_msg_history",
            group_id=group_id,
            message_id=message_id,
            count=count,
            reverse_order=reverse_order,
        )
        if isinstance(result, dict):
            raw = result.get("messages")
        elif isinstance(result, list):
            raw = result
        else:
            raw = []
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, dict)]

    async def get_msg(self, message_id: int) -> dict[str, Any]:
        result = await self._call("get_msg", message_id=message_id)
        return result if isinstance(result, dict) else {}

    async def send_group_forward_msg(
        self,
        group_id: int,
        messages: list[dict[str, Any]],
        *,
        source: str | None = None,
        summary: str | None = None,
        prompt: str | None = None,
        news: list[dict[str, str]] | None = None,
    ) -> int:
        params: dict[str, Any] = {
            "group_id": group_id,
            "messages": messages,
        }
        if source is not None:
            params["source"] = source
        if summary is not None:
            params["summary"] = summary
        if prompt is not None:
            params["prompt"] = prompt
        if news is not None:
            params["news"] = news

        result = await self._call("send_group_forward_msg", **params)
        if isinstance(result, dict):
            return parse_message_id(result.get("message_id"))
        return parse_message_id(result)

    async def upload_forward_msg(
        self,
        group_id: int,
        messages: list[dict[str, Any]],
    ) -> str:
        result = await self._call(
            "upload_forward_msg",
            group_id=group_id,
            messages=messages,
        )
        if isinstance(result, dict):
            return str(result.get("res_id") or result.get("forward_id") or "")
        return str(result or "")
