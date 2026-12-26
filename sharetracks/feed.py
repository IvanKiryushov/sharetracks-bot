"""The periodic job: find new tracks, check likes, send and update cards, remind."""
import asyncio
import hashlib
import logging
import time
from html import escape

import aiohttp

from .config import Config
from .db import DB
from .describe import Busy, DescribeError, Describer
from .spotify import LoginExpired, Paused, Spotify, SpotifyError
from .telegram import Telegram, TelegramError

log = logging.getLogger(__name__)
NETWORK_ERRORS = (aiohttp.ClientError, asyncio.TimeoutError)


def url_button(text: str, url: str) -> dict:
    return {"inline_keyboard": [[{"text": text, "url": url}]]}


def cover_url(item: dict) -> str | None:
    """The largest cover: album art for a track, episode or show art for a podcast."""
    show = item.get("show") or {}
    images = (item.get("album") or {}).get("images") or item.get("images") or show.get("images")
    return max(images, key=lambda i: i.get("width") or 0).get("url") if images else None


class Feed:
    def __init__(self, cfg: Config, db: DB, tg: Telegram, spotify: Spotify,
                 describer: Describer | None = None):
        self.describer = describer
        self.cfg, self.db, self.tg, self.spotify = cfg, db, tg, spotify
        self.last_ok: float | None = None
        self.problem: str | None = None
        self._lock = asyncio.Lock()

    async def run_forever(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                log.exception("Проверка не удалась, повторю позже")
            await asyncio.sleep(self.cfg.poll_seconds)

    async def tick(self) -> None:
        async with self._lock:
            checked: set[int] = set()
            try:
                await self.find_new_tracks()
                checked = await self.check_likes()
            except Paused:
                self.problem = "Spotify попросил подождать из-за лимита запросов"
                log.warning(self.problem)
            except NETWORK_ERRORS as e:
                self.problem = "нет связи со Spotify"
                log.warning("%s: %r", self.problem, e)
            await self.describe_tracks()
            await self.send_cards()
            await self.refresh_cards()
            await self.remind(checked)
            self.purge()

    # --- Spotify side --------------------------------------------------------

    async def find_new_tracks(self) -> None:
        people = self.db.linked()
        if not people:
            self.problem = "никто ещё не подключил Spotify"
            return
        # Any connected account that can see the playlist will do.
        for p in people:
            try:
                snapshot = await self.spotify.snapshot(p["tg_id"])
                if snapshot != self.db.get_meta("snapshot"):
                    self.store(snapshot, await self.spotify.playlist_items(p["tg_id"]))
            except LoginExpired:
                await self.ask_relogin(p["tg_id"])
            except SpotifyError as e:
                self.problem = f"плейлист не читается (код {e.status})"
                log.warning("Плейлист через %s: %s", p["tg_id"], e)
            else:
                self.last_ok, self.problem = time.time(), None
                return

    def store(self, snapshot: str, items: list[dict]) -> None:
        """Save unseen tracks and queue cards. The first read only sets a baseline."""
        baseline = self.db.get_meta("snapshot") is None
        now = time.time()
        with self.db.conn as conn:
            members = {r["spotify_id"] for r in conn.execute("SELECT spotify_id FROM people")}
            for entry in items:
                item = entry.get("item")
                if not item or not item.get("uri"):
                    continue
                key = hashlib.sha256(f"{item['uri']}|{entry.get('added_at')}".encode()).hexdigest()
                new = conn.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount
                if not new or baseline:
                    continue
                artists = ", ".join(a["name"] for a in item.get("artists") or [] if a.get("name"))
                added_by = (entry.get("added_by") or {}).get("id")
                conn.execute(
                    "INSERT INTO tracks (key, uri, title, artists, url, added_by, seen_at, cover) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        key,
                        item["uri"],
                        item.get("name") or "Без названия",
                        artists or (item.get("show") or {}).get("name", ""),
                        (item.get("external_urls") or {}).get("spotify"),
                        # Do not keep account ids of people who have not connected.
                        added_by if added_by in members else None,
                        now,
                        cover_url(item),
                    ),
                )
                conn.execute(
                    "INSERT INTO cards (track_key, tg_id) SELECT ?, tg_id FROM people WHERE active = 1",
                    (key,),
                )
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('snapshot', ?)", (snapshot,))

    async def check_likes(self) -> set[int]:
        """Update likes and return the people whose library was read successfully."""
        checked = set()
        for p in self.db.linked():
            rows = self.db.all(
                "SELECT t.key, t.uri FROM cards c JOIN tracks t ON t.key = c.track_key "
                "WHERE c.tg_id = ? AND c.liked = 0 AND t.seen_at > ? "
                "AND t.added_by IS NOT ? AND t.uri NOT LIKE 'spotify:local:%'",
                p["tg_id"], time.time() - self.cfg.watch_days * 86400, p["spotify_id"],
            )
            if not rows:
                continue
            try:
                liked = await self.spotify.liked(p["tg_id"], [r["uri"] for r in rows])
            except LoginExpired:
                await self.ask_relogin(p["tg_id"])
                continue
            except SpotifyError as e:
                log.warning("Лайки %s: %s", p["tg_id"], e)
                continue
            for row, is_liked in zip(rows, liked, strict=True):
                if is_liked:
                    self.db.run(
                        "UPDATE cards SET liked = 1 WHERE track_key = ? AND tg_id = ?",
                        row["key"], p["tg_id"],
                    )
            checked.add(p["tg_id"])
        return checked

    def purge(self) -> None:
        """Spotify content may not be stored indefinitely, so drop finished tracks."""
        old = time.time() - self.cfg.watch_days * 86400
        self.db.run("DELETE FROM cards WHERE track_key IN (SELECT key FROM tracks WHERE seen_at <= ?)", old)
        self.db.run("DELETE FROM tracks WHERE seen_at <= ?", old)

    async def describe_tracks(self) -> None:
        """Write descriptions for today's new tracks. A failure never holds a card back."""
        if not self.describer:
            return
        for t in self.db.all(
            "SELECT * FROM tracks WHERE description IS NULL AND describe_tries < 24 "
            "AND seen_at > ? AND uri LIKE 'spotify:track:%' ORDER BY describe_tries, rowid",
            time.time() - 86400,
        ):
            # The daily limit counts attempts, because a failed one may cost money too.
            day, _, used = (self.db.get_meta("described") or "").partition(" ")
            today = time.strftime("%Y-%m-%d", time.gmtime())
            count = int(used) if day == today else 0
            if count >= self.cfg.describe_per_day:
                return
            self.db.set_meta("described", f"{today} {count + 1}")
            self.db.run("UPDATE tracks SET describe_tries = describe_tries + 1 WHERE key = ?", t["key"])
            try:
                text = await self.describer.describe(
                    t["artists"], t["title"], patient=t["describe_tries"] < 3
                )
            except (Busy, *NETWORK_ERRORS) as e:
                # An outage costs nothing: keep trying for about two hours.
                log.warning("Описание отложено: %s", e if isinstance(e, Busy) else type(e).__name__)
                self.db.set_meta("described", f"{today} {count}")
                return
            except DescribeError as e:
                log.warning("Описание не получено: %s", e)
                # A bad answer is paid for, so it gets three tries and not twenty-four.
                self.db.run("UPDATE tracks SET describe_tries = describe_tries + 7 WHERE key = ?", t["key"])
                return
            except Exception:
                log.exception("Описание не получено")
                return
            self.db.run("UPDATE tracks SET description = ? WHERE key = ?", text, t["key"])

    # --- Telegram side -------------------------------------------------------

    def render(self, track_key: str) -> str:
        t = self.db.one("SELECT * FROM tracks WHERE key = ?", track_key)
        adder = self.db.one("SELECT name FROM people WHERE spotify_id = ?", t["added_by"])
        who = adder["name"] if adder else "участник без подключённого Spotify"
        title = f"<b>{escape(t['title'])}</b>"
        if t["artists"]:
            title += f" — {escape(t['artists'])}"
        lines = [f"🎵 {title}", f"Кто добавил: {escape(who)}"]
        if t["description"]:
            lines += ["", t["description"], ""]
        if not t["uri"].startswith("spotify:local:"):
            for p in self.db.all(
                "SELECT p.*, c.liked FROM cards c JOIN people p ON p.tg_id = c.tg_id "
                "WHERE c.track_key = ? AND p.spotify_id IS NOT ? ORDER BY p.rowid",
                track_key, t["added_by"],
            ):
                if p["liked"]:
                    status = "✅ в любимых"
                elif p["refresh_token"]:
                    status = "▫️ пока не в любимых"
                else:
                    status = "Spotify не подключён"
                lines.append(f"{escape(p['name'])}: {status}")
            lines.append("Данные: Spotify")
        return "\n".join(lines)

    async def send_cards(self) -> None:
        for c in self.db.all(
            "SELECT c.*, t.url, t.cover FROM cards c JOIN tracks t ON t.key = c.track_key "
            "JOIN people p ON p.tg_id = c.tg_id "
            "WHERE c.message_id IS NULL AND p.active = 1 ORDER BY t.rowid"
        ):
            text = self.render(c["track_key"])
            markup = url_button("Слушать в Spotify", c["url"]) if c["url"] else None
            message = await self.say(c["tg_id"], text, markup, c["cover"])
            if message:
                self.db.run(
                    "UPDATE cards SET message_id = ?, sent_at = ?, text = ?, photo = ? "
                    "WHERE track_key = ? AND tg_id = ?",
                    message["message_id"], time.time(), text, "photo" in message,
                    c["track_key"], c["tg_id"],
                )

    async def refresh_cards(self) -> None:
        """Edit recent cards whose text no longer matches the current likes."""
        for c in self.db.all(
            "SELECT c.*, t.url FROM cards c JOIN tracks t ON t.key = c.track_key "
            "JOIN people p ON p.tg_id = c.tg_id "
            "WHERE c.message_id IS NOT NULL AND p.active = 1 AND t.seen_at > ?",
            time.time() - self.cfg.watch_days * 86400,
        ):
            text = self.render(c["track_key"])
            if text == c["text"]:
                continue
            try:
                await self.tg.edit(
                    c["tg_id"], c["message_id"], text,
                    url_button("Слушать в Spotify", c["url"]) if c["url"] else None,
                    photo=bool(c["photo"]),
                )
            except TelegramError as e:
                log.warning("Карточка не обновлена: %s", e)
                if e.code != 400:
                    continue  # Try again on the next check.
                # 400: deleted or already identical, nothing left to update.
            self.db.run(
                "UPDATE cards SET text = ? WHERE track_key = ? AND tg_id = ?",
                text, c["track_key"], c["tg_id"],
            )

    async def remind(self, checked: set[int]) -> None:
        """One reminder per track, and only right after a successful like check."""
        for tg_id in checked:
            p = self.db.person(tg_id)
            rows = self.db.all(
                "SELECT t.* FROM cards c JOIN tracks t ON t.key = c.track_key "
                "WHERE c.tg_id = ? AND c.liked = 0 AND c.reminded = 0 AND c.sent_at < ? "
                # An unknown adder could be this very person: do not remind.
                "AND t.seen_at > ? AND t.added_by IS NOT NULL AND t.added_by IS NOT ? "
                "AND t.uri NOT LIKE 'spotify:local:%' ORDER BY t.rowid LIMIT 10",
                tg_id,
                time.time() - self.cfg.remind_after_hours * 3600,
                time.time() - self.cfg.watch_days * 86400,
                p["spotify_id"],
            )
            if not rows:
                continue
            lines = ["⏰ Эти треки пока не в любимых. Удалось послушать?"]
            for t in rows:
                name = escape(" — ".join(filter(None, (t["title"], t["artists"]))))
                lines.append(f'• <a href="{escape(t["url"])}">{name}</a>' if t["url"] else f"• {name}")
            lines.append("Данные: Spotify")
            if await self.say(tg_id, "\n".join(lines)):
                for t in rows:
                    self.db.run(
                        "UPDATE cards SET reminded = 1 WHERE track_key = ? AND tg_id = ?",
                        t["key"], tg_id,
                    )

    async def ask_relogin(self, tg_id: int) -> None:
        await self.say(tg_id, "Вход в Spotify истёк или был отозван. Отправьте /link, чтобы войти снова.")

    async def say(
        self, tg_id: int, text: str, markup=None, photo: str | None = None, preview: str | None = None
    ) -> dict | None:
        try:
            return await self.tg.send(tg_id, text, markup, photo, preview)
        except TelegramError as e:
            if photo and e.code == 400:
                # Telegram could not use the cover: the track matters more than the picture.
                log.warning("Карточка без обложки: %s", e)
                return await self.say(tg_id, text, markup)
            log.warning("Сообщение для %s не отправлено: %s", tg_id, e)
            if e.code == 403:
                # Blocked the bot. /start brings the person back.
                self.db.run("UPDATE people SET active = 0 WHERE tg_id = ?", tg_id)
                self.db.forget_spotify(tg_id)
            elif e.code == 429:
                await asyncio.sleep(min(e.retry_after, 60))
        return None
