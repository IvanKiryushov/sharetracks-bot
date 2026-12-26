"""Telegram commands and the Spotify login callback page."""
import asyncio
import logging
import re
import secrets
import time
from html import escape
from urllib.parse import parse_qs, urlsplit

from aiohttp import web

from .config import Config
from .db import DB
from .feed import Feed, url_button
from .spotify import LoginFailed, Spotify
from .telegram import Telegram, TelegramError

log = logging.getLogger(__name__)

YANDEX = re.compile(r"\bmusic\.yandex\.(ru|com|by|kz|uz)/\S*")
YANDEX_TRACK = re.compile(r"music\.yandex\.\w+/((?:album/\d+/)?track/\d+)(?!\w)")

COMMANDS = {
    "link": "Подключить Spotify",
    "status": "Кто подключён и всё ли работает",
    "invite": "Ссылка-приглашение для друга",
    "unlink": "Отключить свой Spotify",
    "privacy": "Условия и данные",
}
# Spotify requires terms and a privacy policy to be shown before sign-up.
PRIVACY = """<b>Условия и данные</b>

Это частный некоммерческий бот для друзей. Он не связан со Spotify, и Spotify за него не отвечает. Бот работает «как есть», без гарантий. Пользуясь им, вы соглашаетесь не копировать его данные из Spotify и не пытаться взломать бота или Spotify.

<b>Что бот хранит:</b> ваш Telegram ID и имя, ID аккаунта Spotify, ключ доступа только для чтения, а для новых треков плейлиста ещё название, ссылку на обложку, кто добавил и есть ли трек у вас в любимых.

<b>Зачем:</b> чтобы присылать новые треки, отметки о лайках и одно напоминание.

<b>Кто видит:</b> остальные участники бота видят ваше имя, какие треки вы добавили и какие из них у вас в любимых. Ссылки на треки Яндекс Музыки, которые вы пришлёте боту, он перешлёт им с вашим именем и у себя не сохранит. Сообщения идут через Telegram. База лежит на сервере владельца бота. Данные об участниках больше никому не передаются и не продаются.

<b>Сколько хранит:</b> данные о треке 14 дней. Данные Spotify удаляются сразу по команде /unlink. Уже отправленные сообщения остаются в чатах. С вопросами обращайтесь к тому, кто вас пригласил."""
CONNECTED = "Готово, Spotify подключён. Новые треки будут приходить сюда в течение нескольких минут."


PRIVACY_AI = """

<b>Описания треков:</b> исполнитель и название нового трека передаются {service}. Данные об участниках, лайках и плейлисте туда не попадают. ИИ может ошибаться."""
AI_SERVICES = {
    "gemini": "ИИ-сервису Gemini компании Google",
    "claude": "ИИ-сервису Claude компании Anthropic, он ищет факты в интернете",
}


class Commands:
    def __init__(self, cfg: Config, db: DB, tg: Telegram, spotify: Spotify, feed: Feed):
        self.cfg, self.db, self.tg, self.spotify, self.feed = cfg, db, tg, spotify, feed
        self._tasks: set[asyncio.Task] = set()

    async def run_forever(self) -> None:
        async for message in self.tg.messages():
            try:
                await self.handle(message)
            except TelegramError as e:
                log.warning("Ответ не отправлен: %s", e)
            except Exception:
                log.exception("Сообщение не обработано")

    async def handle(self, message: dict) -> None:
        text, user = message.get("text"), message.get("from")
        if not text or not user or message["chat"]["type"] != "private":
            return
        tg_id = user["id"]
        command, _, args = text.strip().partition(" ")
        if command == "/start":
            await self.start(tg_id, user["first_name"], args.strip())
            return
        person = self.db.person(tg_id)
        if not person or not person["active"]:
            return
        if "state=" in text:
            await self.pasted_address(tg_id, text)
        elif link := YANDEX.search(text):
            await self.share_yandex(person, link[0])
        elif command == "/link":
            await self.send_login(tg_id)
        elif command == "/invite":
            await self.tg.send(
                tg_id,
                "Перешлите другу эту ссылку. Сначала добавьте его аккаунт в Spotify Dashboard, "
                f"раздел User Management.\n{self.invite_link()}",
            )
        elif command == "/privacy":
            await self.tg.send(tg_id, self.privacy())
        elif command == "/unlink":
            await self.unlink(tg_id)
        elif command == "/status":
            await self.status(tg_id)
        else:
            await self.tg.send(
                tg_id,
                "Команды: " + ", ".join(f"/{c}" for c in COMMANDS)
                + "\n\nПришлите ссылку на трек из Яндекс Музыки, и я покажу его всем участникам.",
            )

    async def share_yandex(self, person, link: str) -> None:
        """Pass a track link on to everyone. Telegram's own preview shows title, artist and cover."""
        track = YANDEX_TRACK.match(link)
        if not track:
            await self.tg.send(
                person["tg_id"],
                "Это ссылка не на трек. Откройте трек в Яндекс Музыке, нажмите «Поделиться» "
                "и пришлите ссылку на него.",
            )
            return
        # Rebuilt from its ids, so tracking parameters are not passed on.
        url = f"https://music.yandex.ru/{track[1]}"
        text = f'🎵 <a href="{url}">Трек из Яндекс Музыки</a>\nКто прислал: {escape(person["name"])}'
        for p in self.db.all("SELECT tg_id FROM people WHERE active = 1 ORDER BY rowid"):
            await self.feed.say(p["tg_id"], text, url_button("Слушать в Яндекс Музыке", url), preview=url)

    def privacy(self) -> str:
        if not self.cfg.descriptions:
            return PRIVACY
        service = AI_SERVICES[self.cfg.describe_provider]
        if self.cfg.describe_provider == "gemini":
            service += ", в поиск Википедии" if self.cfg.wikipedia else ""
            service += ", в поисковый сервис Tavily" if self.cfg.tavily_key else ""
        return PRIVACY + PRIVACY_AI.format(service=service)

    def invite_code(self) -> str:
        code = self.db.get_meta("invite")
        if not code:
            code = secrets.token_urlsafe(16)
            self.db.set_meta("invite", code)
        return code

    def invite_link(self) -> str:
        return f"https://t.me/{self.tg.username}?start={self.invite_code()}"

    async def start(self, tg_id: int, name: str, code: str) -> None:
        invited = secrets.compare_digest(code.encode(), self.invite_code().encode())
        if not self.db.person(tg_id) and not invited:
            await self.tg.send(tg_id, "Это закрытый бот. Попросите у друга ссылку-приглашение.")
            return
        self.db.run(
            "INSERT INTO people (tg_id, name) VALUES (?, ?) "
            "ON CONFLICT (tg_id) DO UPDATE SET name = excluded.name, active = 1",
            tg_id, name,
        )
        await self.tg.send(
            tg_id,
            "Привет! Я слежу за общим плейлистом: присылаю новые треки и показываю, "
            "добавил ли их кто-то в любимые.",
        )
        if not self.db.person(tg_id)["refresh_token"]:
            await self.send_login(tg_id)

    async def send_login(self, tg_id: int) -> None:
        await self.tg.send(tg_id, self.privacy())
        text = (
            "Подключите Spotify, чтобы бот видел, какие треки из общего плейлиста у вас "
            "в любимых. Эту отметку увидят остальные участники. Менять что-либо в вашем "
            "аккаунте бот не может.\n\nНажимая кнопку, вы принимаете условия выше."
        )
        if self.cfg.local_redirect:
            text += (
                "\n\nПосле входа страница, скорее всего, не откроется. Это нормально: скопируйте "
                "её адрес целиком (он начинается с "
                f"<code>{escape(self.cfg.redirect_uri)}</code>) и пришлите сюда."
            )
        await self.tg.send(tg_id, text, url_button("Согласен, войти в Spotify", self.spotify.login_url(tg_id)))

    async def pasted_address(self, tg_id: int, text: str) -> None:
        query = parse_qs(urlsplit(text.strip()).query)
        state, code = (query.get(k, [None])[0] for k in ("state", "code"))
        try:
            await self.spotify.finish_login(state or "", code, tg_id=tg_id)
        except LoginFailed as e:
            await self.tg.send(tg_id, str(e))
            return
        await self.tg.send(tg_id, CONNECTED)
        # Check right away instead of waiting for the next poll.
        task = asyncio.create_task(self.feed.tick())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def unlink(self, tg_id: int) -> None:
        self.db.forget_spotify(tg_id)
        await self.tg.send(tg_id, "Spotify отключён, ваши данные Spotify удалены из базы бота. Вернуть: /link")

    async def status(self, tg_id: int) -> None:
        lines = [
            f"{'✅' if p['refresh_token'] else '▫️'} {escape(p['name'])}: "
            f"Spotify {'подключён' if p['refresh_token'] else 'не подключён'}"
            for p in self.db.all("SELECT * FROM people WHERE active = 1 ORDER BY rowid")
        ]
        if self.feed.last_ok:
            minutes = int((time.time() - self.feed.last_ok) / 60)
            lines.append(f"Плейлист проверен {minutes} мин назад")
        if self.feed.problem:
            lines.append(f"⚠️ {escape(self.feed.problem)}")
        await self.tg.send(tg_id, "\n".join(lines))


def build_web(cfg: Config, spotify: Spotify, feed: Feed) -> web.Application:
    async def callback(request: web.Request) -> web.Response:
        try:
            tg_id = await spotify.finish_login(
                request.query.get("state", ""), request.query.get("code")
            )
        except LoginFailed as e:
            return web.Response(text=str(e), status=400)
        await feed.say(tg_id, CONNECTED)
        return web.Response(text="Готово, Spotify подключён. Можно вернуться в Telegram.")

    app = web.Application()
    app.router.add_get(cfg.callback_path, callback)
    return app
