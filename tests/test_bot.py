"""Runs the real bot code against fake Spotify and Telegram HTTP servers."""
import time
from urllib.parse import parse_qs, urlsplit

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from sharetracks.bot import Commands, build_web
from sharetracks.config import Config, playlist_id
from sharetracks.db import DB
from sharetracks.describe import Busy, DescribeError
from sharetracks.feed import Feed
from sharetracks.spotify import Spotify
from sharetracks.telegram import Telegram, TelegramError

ANN, BOB = 1, 2


def entry(n, by, added_at=None):
    return {
        "added_at": added_at or f"2026-12-{n:02d}T10:00:00Z",
        "added_by": {"id": by},
        "item": {
            "uri": f"spotify:track:{n}",
            "name": f"Song <{n}>",
            "artists": [{"name": "A & B"}],
            "album": {"images": [{"url": f"https://i.scdn.co/{n}-s", "width": 64},
                                 {"url": f"https://i.scdn.co/{n}", "width": 640}]},
            "external_urls": {"spotify": f"https://open.spotify.com/track/{n}"},
        },
    }


class World:
    """State of the fake services."""

    def __init__(self):
        self.items, self.snapshot = [entry(1, "bob_sp")], "s1"
        self.likes = {"ann_sp": set(), "bob_sp": set()}
        self.calls, self.sent, self.edits = [], [], []
        self.token_error = self.api_status = self.me_status = None
        self.reject_access = set()
        self.blocked = set()
        self.bad_cover = False
        self.refreshes = 0
        self.offsets, self.updates = [], []

    def add(self, *entries):
        self.items += entries
        self.snapshot += "x"

    async def token(self, r):
        form = await r.post()
        assert "client_secret" not in form and form["client_id"] == "cid"
        if self.token_error:
            return web.json_response({"error": self.token_error}, status=400)
        if form["grant_type"] == "authorization_code":
            assert form["code_verifier"]
            who = form["code"]
        else:
            self.refreshes += 1
            who = form["refresh_token"].split("-")[1]
        return web.json_response({
            "access_token": f"a-{who}-{self.refreshes}", "refresh_token": f"r-{who}", "expires_in": 3600,
        })

    async def spotify(self, r):
        self.calls.append(r.path)
        token = r.headers["Authorization"].removeprefix("Bearer ")
        who = token.split("-")[1]
        if token in self.reject_access:
            return web.json_response({}, status=401)
        if self.api_status:
            return web.json_response({}, status=self.api_status, headers={"Retry-After": "500"})
        if r.path == "/v1/me":
            return web.json_response({"id": who}, status=self.me_status or 200)
        if r.path == "/v1/me/library/contains":
            uris = r.query["uris"].split(",")
            assert len(uris) <= 40
            return web.json_response([u in self.likes[who] for u in uris])
        if r.path.endswith("/items"):
            start = int(r.query["offset"])
            more = start + 100 < len(self.items)
            return web.json_response({"items": self.items[start:start + 100], "next": "u" if more else None})
        return web.json_response({"snapshot_id": self.snapshot})

    async def telegram(self, r):
        method, form = r.path.rsplit("/", 1)[1], await r.json()
        if method == "getUpdates":
            self.offsets.append(form["offset"])
            result = self.updates.pop(0) if self.updates else []
        else:
            if int(form["chat_id"]) in self.blocked:
                return web.json_response(
                    {"ok": False, "error_code": 403, "description": "Forbidden: bot was blocked"}, status=403)
            if method == "sendPhoto" and self.bad_cover:
                return web.json_response(
                    {"ok": False, "error_code": 400, "description": "failed to get HTTP URL content"}, status=400)
            form["method"], form["text"] = method, form.get("text") or form["caption"]
            (self.sent if method.startswith("send") else self.edits).append(form)
            result = {"message_id": len(self.sent)} | ({"photo": []} if method == "sendPhoto" else {})
        return web.json_response({"ok": True, "result": result})

    def to(self, who):
        return [m["text"] for m in self.sent if int(m["chat_id"]) == who]


@pytest.fixture
async def env():
    w = World()
    app = web.Application()
    app.router.add_post("/api/token", w.token)
    app.router.add_get("/v1/{p:.*}", w.spotify)
    app.router.add_post("/bot{p:.*}", w.telegram)
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        base = str(server.make_url("")).rstrip("/")
        cfg = Config("1:x", "cid", "PL")
        db = DB(":memory:")
        w.tg = tg = Telegram("1:x", http, api=base)
        w.db, w.sp = db, Spotify(cfg, db, http, api=base + "/v1", accounts=base)
        w.feed = Feed(cfg, db, tg, w.sp)
        w.web = build_web(cfg, w.sp, w.feed)
        w.commands = Commands(cfg, db, tg, w.sp, w.feed)

        async def say(who, text):
            name = {1: "Ann", 2: "Bob"}.get(who, "X")
            await w.commands.handle({
                "from": {"id": who, "first_name": name},
                "chat": {"id": who, "type": "private"}, "text": text})

        w.say = say
        yield w


async def join(w, who, account=None):
    await w.say(who, f"/start {w.commands.invite_code()}")
    if account:
        state = parse_qs(urlsplit(w.sp.login_url(who)).query)["state"][0]
        await w.sp.finish_login(state, account)


async def both(w):
    await join(w, ANN, "ann_sp")
    await join(w, BOB, "bob_sp")
    await w.feed.tick()
    w.sent.clear()


async def test_stranger_is_refused(env):
    await env.say(77, "/start wrong")
    await env.say(77, "/status")
    assert len(env.sent) == 1 and "закрытый" in env.sent[0]["text"]
    assert not env.db.person(77)


async def test_login_by_pasted_address(env):
    await join(env, ANN)
    await join(env, BOB)
    state = parse_qs(urlsplit(env.sp.login_url(ANN)).query)["state"][0]
    address = f"http://127.0.0.1:8000/callback?code=ann_sp&state={state}"
    await env.say(BOB, address)
    assert not env.db.person(BOB)["refresh_token"]
    await env.say(ANN, address)
    assert env.db.person(ANN)["spotify_id"] == "ann_sp"
    await env.say(ANN, address)
    assert "устарела" in env.to(ANN)[-1]


async def test_login_by_callback_page(env):
    await join(env, ANN)
    state = parse_qs(urlsplit(env.sp.login_url(ANN)).query)["state"][0]
    async with TestServer(env.web) as s, aiohttp.ClientSession() as http:
        async with http.get(s.make_url(f"/callback?code=ann_sp&state={state}")) as r:
            assert r.status == 200
        async with http.get(s.make_url("/callback?code=x&state=bad")) as r:
            assert r.status == 400
    assert env.db.person(ANN)["refresh_token"]


async def test_account_missing_from_user_management(env):
    await join(env, ANN)
    env.me_status = 403
    state = parse_qs(urlsplit(env.sp.login_url(ANN)).query)["state"][0]
    await env.say(ANN, f"http://127.0.0.1:8000/callback?code=ann_sp&state={state}")
    assert "User Management" in env.to(ANN)[-1]
    assert not env.db.person(ANN)["refresh_token"]


async def test_old_tracks_are_silent_and_new_one_is_posted_once(env):
    await both(env)
    await env.feed.tick()
    assert env.sent == []
    env.likes["ann_sp"].add("spotify:track:2")
    env.add(entry(2, "bob_sp"))
    await env.feed.tick()
    await env.feed.tick()
    assert len(env.sent) == 2
    text = env.to(ANN)[0]
    assert "Song &lt;2&gt;" in text and "Кто добавил: Bob" in text
    assert "Ann: ✅ в любимых" in text and "Bob:" not in text.split("\n", 2)[2]
    assert text.endswith("Данные: Spotify")


async def test_later_like_edits_both_cards(env):
    await both(env)
    env.add(entry(2, "bob_sp"))
    await env.feed.tick()
    assert "пока не в любимых" in env.to(BOB)[0] and not env.edits
    env.likes["ann_sp"].add("spotify:track:2")
    await env.feed.tick()
    await env.feed.tick()
    assert len(env.edits) == 2 and all("✅" in e["text"] for e in env.edits)


async def test_cover_card_is_edited_by_caption(env):
    await both(env)
    env.add(entry(2, "bob_sp"))
    await env.feed.tick()
    assert env.sent[0]["method"] == "sendPhoto" and env.sent[0]["photo"] == "https://i.scdn.co/2"
    assert env.sent[0]["reply_markup"]
    env.likes["ann_sp"].add("spotify:track:2")
    await env.feed.tick()
    assert {e["method"] for e in env.edits} == {"editMessageCaption"}


class FakeDescriber:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    async def describe(self, artist, title, patient=False):
        self.asked.append((artist, title))
        answer = self.answers.pop(0) if self.answers else ""
        if isinstance(answer, Exception):
            raise answer
        return answer


async def test_description_failure_does_not_delay_the_card(env):
    await both(env)
    env.feed.describer = FakeDescriber(DescribeError("busy"), "💡 Факт")
    env.add(entry(2, "bob_sp"))
    await env.feed.tick()
    assert len(env.sent) == 2 and "💡" not in env.to(ANN)[0]
    await env.feed.tick()
    await env.feed.tick()
    assert len(env.edits) == 2 and "💡 Факт" in env.edits[0]["text"]
    assert env.feed.describer.asked == [("A & B", "Song <2>")] * 2


async def test_outage_is_retried_longer_than_a_bad_answer(env):
    await both(env)
    env.add(entry(2, "bob_sp"))
    env.feed.describer = FakeDescriber(*[Busy("503")] * 30)
    for _ in range(30):
        await env.feed.tick()
    assert len(env.feed.describer.asked) == 24
    assert env.db.get_meta("described").endswith(" 0")
    env.db.run("UPDATE tracks SET describe_tries = 0")
    env.feed.describer = FakeDescriber(*[DescribeError("SAFETY")] * 30)
    for _ in range(30):
        await env.feed.tick()
    assert len(env.feed.describer.asked) == 3


async def test_daily_description_limit(env):
    await both(env)
    env.feed.describer = FakeDescriber()
    env.add(*(entry(n, "bob_sp") for n in range(2, 27)))
    await env.feed.tick()
    await env.feed.tick()
    assert len(env.feed.describer.asked) == 20 and len(env.to(ANN)) == 25


async def test_unusable_cover_falls_back_to_text(env):
    await both(env)
    env.bad_cover = True
    env.add(entry(2, "bob_sp"))
    await env.feed.tick()
    env.likes["ann_sp"].add("spotify:track:2")
    await env.feed.tick()
    assert [m["method"] for m in env.sent] == ["sendMessage"] * 2
    assert {e["method"] for e in env.edits} == {"editMessageText"}


def test_old_database_is_upgraded(tmp_path):
    path = str(tmp_path / "a.db")
    db = DB(path)
    db.conn.executescript("ALTER TABLE tracks DROP COLUMN cover; ALTER TABLE tracks DROP COLUMN description; "
                            "ALTER TABLE tracks DROP COLUMN describe_tries; ALTER TABLE cards DROP COLUMN photo;")
    db.run("INSERT INTO people (tg_id, name) VALUES (1, 'Ann')")
    db.run("INSERT INTO tracks VALUES ('k', 'u', 't', 'a', NULL, NULL, 1)")
    db.run("INSERT INTO cards (track_key, tg_id, message_id) VALUES ('k', 1, 5)")
    db.conn.close()
    upgraded = DB(path)
    assert upgraded.one("SELECT photo FROM cards")["photo"] == 0
    assert upgraded.one("SELECT cover FROM tracks")["cover"] is None
    assert upgraded.one("SELECT description FROM tracks")["description"] is None


async def test_reminder_once_and_never_to_the_adder(env):
    await both(env)
    env.add(entry(2, "bob_sp"))
    await env.feed.tick()
    env.sent.clear()
    env.db.run("UPDATE cards SET sent_at = ?", time.time() - 49 * 3600)
    await env.feed.tick()
    await env.feed.tick()
    assert len(env.sent) == 1 and "Song &lt;2&gt;" in env.to(ANN)[0]


async def test_no_reminder_when_likes_cannot_be_checked(env):
    await both(env)
    env.add(entry(2, "bob_sp"))
    await env.feed.tick()
    env.sent.clear()
    env.db.run("UPDATE cards SET sent_at = 1")
    env.api_status = 429
    await env.feed.tick()
    calls = len(env.calls)
    await env.feed.tick()
    assert env.sent == [] and len(env.calls) == calls  # paused by Retry-After


async def test_rejected_access_token_is_refreshed(env):
    await both(env)
    env.reject_access.add("a-ann_sp-0")
    await env.feed.tick()
    assert env.refreshes == 1 and env.feed.problem is None


async def test_expired_login_asks_once_and_other_account_reads(env):
    await both(env)
    env.db.run("UPDATE people SET expires_at = 0 WHERE tg_id = ?", ANN)
    env.token_error = "invalid_grant"
    env.add(entry(2, "ann_sp"))
    await env.feed.tick()
    await env.feed.tick()
    assert sum("/link" in t for t in env.to(ANN)) == 1
    assert "Song &lt;2&gt;" in env.to(BOB)[0]
    assert env.db.person(ANN)["spotify_id"] is None


async def test_wrong_client_id_keeps_login(env):
    await both(env)
    env.db.run("UPDATE people SET expires_at = 0")
    env.token_error = "invalid_client"
    await env.feed.tick()
    assert env.db.person(ANN)["refresh_token"] and env.feed.problem


async def test_blocked_bot_and_long_playlist(env):
    await both(env)
    env.blocked.add(BOB)
    env.add(*(entry(n, "bob_sp") for n in range(2, 122)))
    await env.feed.tick()
    assert len(env.to(ANN)) == 120
    assert not env.db.person(BOB)["active"]


async def test_terms_come_before_the_login_button(env):
    await join(env, ANN)
    texts = env.to(ANN)
    assert "Условия и данные" in texts[-2] and "reply_markup" in env.sent[-1]


async def test_finished_tracks_are_deleted_and_not_reposted(env):
    await both(env)
    assert not env.db.all("SELECT * FROM tracks")  # the baseline stores no content
    env.add(entry(2, "bob_sp"))
    await env.feed.tick()
    env.db.run("UPDATE tracks SET seen_at = 1")
    await env.feed.tick()
    assert not env.db.all("SELECT * FROM tracks") and not env.db.all("SELECT * FROM cards")
    env.sent.clear()
    env.snapshot += "y"
    await env.feed.tick()
    assert env.sent == []


async def test_unlink_deletes_spotify_data(env):
    await both(env)
    env.add(entry(2, "ann_sp"))
    await env.feed.tick()
    await env.say(ANN, "/unlink")
    dump = "\n".join(env.db.conn.iterdump())
    assert "ann_sp" not in dump
    p = env.db.person(ANN)
    assert (p["access_token"], p["refresh_token"], p["spotify_id"]) == (None, None, None)


async def test_polling_acknowledges_updates_and_ignores_groups(env):
    msg = {"from": {"id": ANN, "first_name": "Ann"}, "chat": {"id": ANN, "type": "private"}, "text": "/start"}
    env.updates = [[{"update_id": 41, "message": msg}], [{"update_id": 42, "message": msg}]]
    stream = env.tg.messages()
    assert (await anext(stream))["text"] == "/start"
    await anext(stream)
    assert env.offsets == [0, 42]
    await stream.aclose()
    await env.commands.handle(msg | {"chat": {"id": -5, "type": "group"}})
    assert env.sent == []


async def test_connection_error_does_not_reveal_token(env):
    broken = Telegram("SECRET", env.tg.http, api="http://127.0.0.1:1")
    with pytest.raises(TelegramError) as e:
        await broken.send(1, "x")
    assert "SECRET" not in str(e.value)


@pytest.mark.parametrize("value", [
    "0123456789abcdefABCDEF",
    "https://open.spotify.com/playlist/0123456789abcdefABCDEF?si=zz",
    "https://open.spotify.com/intl-ru/playlist/0123456789abcdefABCDEF",
    "spotify:playlist:0123456789abcdefABCDEF",
])
def test_playlist_link_formats(value):
    assert playlist_id(value) == "0123456789abcdefABCDEF"


def test_bad_playlist_link():
    with pytest.raises(SystemExit):
        playlist_id("https://open.spotify.com/track/0123456789abcdefABCDEF")


@pytest.mark.parametrize("sent, path", [
    ("Слушай https://music.yandex.ru/album/5307396/track/38633706?utm_source=x&ref_id=y", "album/5307396/track/38633706"),
    ("https://music.yandex.com/track/38633706", "track/38633706"),
    ("https://music.yandex.ru/track/38633706.", "track/38633706"),
])
async def test_yandex_track_link_goes_to_everyone(env, sent, path):
    await join(env, ANN)
    await join(env, BOB)
    env.db.run("UPDATE people SET name = '<Ann>' WHERE tg_id = ?", ANN)
    env.sent.clear()
    await env.say(ANN, sent)
    assert [m["chat_id"] for m in env.sent] == [ANN, BOB]
    url = f"https://music.yandex.ru/{path}"
    for m in env.sent:
        assert url in m["text"] and "&lt;Ann&gt;" in m["text"] and "utm" not in m["text"]
        assert m["link_preview_options"]["url"] == url
        assert m["reply_markup"]["inline_keyboard"][0][0]["url"] == url
    assert not env.db.all("SELECT * FROM tracks")


@pytest.mark.parametrize("sent", [
    "https://music.yandex.ru/album/5307396",
    "https://music.yandex.ru/users/a/playlists/3",
    "https://music.yandex.ru/track/12abc",
])
async def test_other_yandex_links_are_explained_to_the_sender_only(env, sent):
    await join(env, ANN)
    await join(env, BOB)
    env.sent.clear()
    await env.say(ANN, sent)
    assert [m["chat_id"] for m in env.sent] == [ANN]
    assert "не на трек" in env.to(ANN)[0]


async def test_stranger_cannot_share_yandex_track(env):
    await join(env, ANN)
    env.sent.clear()
    await env.say(9, "https://music.yandex.ru/track/1")
    assert not env.sent
