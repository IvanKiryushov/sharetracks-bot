"""The few Telegram Bot API calls this bot needs.

A full framework would use about three times more memory on a small server.
"""
import asyncio
import logging
from collections.abc import AsyncIterator

import aiohttp

log = logging.getLogger(__name__)


class TelegramError(Exception):
    def __init__(self, code: int, description: str, retry_after: int = 0):
        super().__init__(f"Telegram {code}: {description}")
        self.code, self.retry_after = code, retry_after


class Telegram:
    def __init__(self, token: str, http: aiohttp.ClientSession, api: str = "https://api.telegram.org"):
        self.http, self._base = http, f"{api}/bot{token}"
        self.username = ""

    async def call(self, method: str, http_timeout: float = 30, **params):
        """Call a method. Error texts never include the URL, which holds the token."""
        try:
            async with self.http.post(
                f"{self._base}/{method}", json=params, timeout=aiohttp.ClientTimeout(total=http_timeout)
            ) as resp:
                data = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
            raise TelegramError(0, f"нет связи ({type(e).__name__})") from None
        if not isinstance(data, dict) or not data.get("ok"):
            data = data if isinstance(data, dict) else {}
            raise TelegramError(
                data.get("error_code", 0),
                data.get("description", "неизвестный ответ"),
                (data.get("parameters") or {}).get("retry_after", 0),
            )
        return data["result"]

    async def send(
        self, chat_id: int, text: str, markup: dict | None = None, photo: str | None = None,
        preview: str | None = None,
    ) -> dict:
        """Send a message. Telegram downloads the photo or the previewed page by itself."""
        extra = {"reply_markup": markup} if markup else {}
        if photo:
            return await self.call(
                "sendPhoto", chat_id=chat_id, photo=photo, caption=text, parse_mode="HTML", **extra
            )
        return await self.call(
            "sendMessage", chat_id=chat_id, text=text, parse_mode="HTML",
            link_preview_options=(
                {"url": preview, "prefer_large_media": True} if preview else {"is_disabled": True}
            ),
            **extra,
        )

    async def edit(
        self, chat_id: int, message_id: int, text: str, markup: dict | None = None, photo: bool = False
    ) -> None:
        extra = {"reply_markup": markup} if markup else {}
        extra["caption" if photo else "text"] = text
        await self.call(
            "editMessageCaption" if photo else "editMessageText",
            chat_id=chat_id, message_id=message_id, parse_mode="HTML", **extra,
        )

    async def messages(self) -> AsyncIterator[dict]:
        """Yield incoming messages forever, using long polling."""
        offset = 0
        while True:
            try:
                updates = await self.call(
                    "getUpdates", http_timeout=70,
                    offset=offset, timeout=50, allowed_updates=["message"],
                )
            except TelegramError as e:
                if e.code in (401, 404):
                    raise SystemExit("Telegram не принял TELEGRAM_BOT_TOKEN. Проверьте файл .env.") from None
                log.warning("Не получил сообщения, повторю: %s", e)
                await asyncio.sleep(max(e.retry_after, 5))
                continue
            for update in updates:
                offset = update["update_id"] + 1
                if "message" in update:
                    yield update["message"]
