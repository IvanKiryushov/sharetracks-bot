"""Spotify Web API client: PKCE login, token refresh, playlist and library reads."""
import asyncio
import base64
import hashlib
import secrets
import time
from collections import defaultdict
from urllib.parse import urlencode

import aiohttp

from .config import Config
from .db import DB

SCOPES = "playlist-read-private playlist-read-collaborative user-library-read"
LOGIN_TTL = 30 * 60


class SpotifyError(Exception):
    def __init__(self, status: int, detail: str = ""):
        super().__init__(f"Spotify {status}: {detail}")
        self.status = status


class Paused(Exception):
    """Spotify asked us to wait (rate limit or quota)."""


class LoginExpired(Exception):
    """The user has to sign in to Spotify again."""


class LoginFailed(Exception):
    """A login attempt failed; the message is safe to show to the user."""


class Spotify:
    def __init__(
        self,
        cfg: Config,
        db: DB,
        http: aiohttp.ClientSession,
        api: str = "https://api.spotify.com/v1",
        accounts: str = "https://accounts.spotify.com",
    ):
        self.cfg, self.db, self.http = cfg, db, http
        self.api, self.accounts = api, accounts
        self.paused_until = 0.0
        self._locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

    # --- login ---------------------------------------------------------------

    def login_url(self, tg_id: int) -> str:
        state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        self.db.run("DELETE FROM logins WHERE created_at < ?", time.time() - LOGIN_TTL)
        self.db.run("INSERT INTO logins VALUES (?, ?, ?, ?)", state, tg_id, verifier, time.time())
        return f"{self.accounts}/authorize?" + urlencode({
            "client_id": self.cfg.client_id,
            "response_type": "code",
            "redirect_uri": self.cfg.redirect_uri,
            "scope": SCOPES,
            "state": state,
            "code_challenge_method": "S256",
            "code_challenge": challenge.rstrip(b"=").decode(),
        })

    async def finish_login(self, state: str, code: str | None, tg_id: int | None = None) -> int:
        """Exchange the code, store tokens and return the Telegram id that signed in.

        tg_id is given when the user pasted the address into the chat: the login
        must then have been started by the same person.
        """
        row = self.db.one("SELECT * FROM logins WHERE state = ?", state)
        if (
            not row
            or row["created_at"] < time.time() - LOGIN_TTL
            or (tg_id is not None and row["tg_id"] != tg_id)
        ):
            raise LoginFailed("Эта ссылка для входа устарела. Отправьте /link и попробуйте ещё раз.")
        if not code:
            raise LoginFailed("Вход в Spotify отменён. Чтобы попробовать снова, отправьте /link.")
        self.db.run("DELETE FROM logins WHERE state = ?", state)
        tg_id = row["tg_id"]

        try:
            token = await self._token({
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.cfg.redirect_uri,
                "client_id": self.cfg.client_id,
                "code_verifier": row["verifier"],
            })
            me = await self._get(token["access_token"], "/me")
        except SpotifyError as e:
            if e.status == 403:
                raise LoginFailed(
                    "Spotify не пустил этот аккаунт. Владелец приложения должен добавить его "
                    "в Spotify Dashboard, раздел User Management, и иметь Premium. "
                    "После этого отправьте /link."
                ) from e
            raise LoginFailed("Spotify не принял вход. Отправьте /link и попробуйте ещё раз.") from e
        except (Paused, aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise LoginFailed("Spotify сейчас не отвечает. Попробуйте /link немного позже.") from e

        if self.db.one(
            "SELECT 1 FROM people WHERE spotify_id = ? AND tg_id != ?", me["id"], tg_id
        ):
            raise LoginFailed("Этот аккаунт Spotify уже подключён у другого участника.")
        async with self._locks[tg_id]:
            self.db.run("UPDATE people SET spotify_id = ? WHERE tg_id = ?", me["id"], tg_id)
            self._save(tg_id, token)
        return tg_id

    def _save(self, tg_id: int, token: dict) -> None:
        # Spotify may omit refresh_token on refresh: the old one then stays valid.
        self.db.run(
            "UPDATE people SET access_token = ?, expires_at = ?, "
            "refresh_token = COALESCE(?, refresh_token) WHERE tg_id = ?",
            token["access_token"],
            time.time() + token.get("expires_in", 3600),
            token.get("refresh_token"),
            tg_id,
        )

    async def _access_token(self, tg_id: int, rejected: str | None = None) -> str:
        async with self._locks[tg_id]:
            p = self.db.person(tg_id)
            if not p or not p["refresh_token"]:
                raise LoginExpired
            if p["access_token"] != rejected and p["expires_at"] > time.time() + 60:
                return p["access_token"]
            try:
                token = await self._token({
                    "grant_type": "refresh_token",
                    "refresh_token": p["refresh_token"],
                    "client_id": self.cfg.client_id,
                })
            except SpotifyError as e:
                if "invalid_grant" not in str(e):
                    raise
                # Expired, or the user removed access in Spotify: treat both as a disconnect.
                self.db.forget_spotify(tg_id)
                raise LoginExpired from e
            self._save(tg_id, token)
            return token["access_token"]

    # --- HTTP ----------------------------------------------------------------

    async def _read(self, resp: aiohttp.ClientResponse) -> dict | list:
        if resp.status == 429:
            try:
                wait = int(resp.headers.get("Retry-After", 60))
            except ValueError:
                wait = 60
            self.paused_until = time.time() + max(wait, 1)
            raise Paused(f"Retry-After {wait}s")
        if resp.status >= 400:
            raise SpotifyError(resp.status, (await resp.text())[:300])
        return await resp.json()

    async def _token(self, form: dict) -> dict:
        async with self.http.post(f"{self.accounts}/api/token", data=form) as resp:
            return await self._read(resp)

    async def _get(self, token: str, path: str, **params):
        if time.time() < self.paused_until:
            raise Paused
        headers = {"Authorization": f"Bearer {token}"}
        async with self.http.get(self.api + path, params=params, headers=headers) as resp:
            return await self._read(resp)

    async def get(self, tg_id: int, path: str, **params):
        token = await self._access_token(tg_id)
        try:
            return await self._get(token, path, **params)
        except SpotifyError as e:
            if e.status != 401:
                raise
        return await self._get(await self._access_token(tg_id, rejected=token), path, **params)

    # --- reads ---------------------------------------------------------------

    async def snapshot(self, tg_id: int) -> str:
        path = f"/playlists/{self.cfg.playlist_id}"
        return (await self.get(tg_id, path, fields="snapshot_id"))["snapshot_id"]

    async def playlist_items(self, tg_id: int) -> list[dict]:
        items, offset = [], 0
        while True:
            page = await self.get(
                tg_id,
                f"/playlists/{self.cfg.playlist_id}/items",
                limit=100,
                offset=offset,
                additional_types="track,episode",
                fields="next,items(added_at,added_by.id,"
                "item(uri,name,artists(name),album.images,images,show(name,images),external_urls.spotify))",
            )
            items += page["items"]
            offset += 100
            if not page.get("next"):
                return items

    async def liked(self, tg_id: int, uris: list[str]) -> list[bool]:
        result: list[bool] = []
        for i in range(0, len(uris), 40):
            result += await self.get(tg_id, "/me/library/contains", uris=",".join(uris[i:i + 40]))
        return result
