import json
from dataclasses import replace

import pytest
from aiohttp import web
import aiohttp
from aiohttp.test_utils import TestServer

from sharetracks.config import Config
from sharetracks.describe import MAX_CHARS, Busy, Claude, DescribeError, Gemini, compose, make_describer
from sharetracks.websearch import WebSearch
from sharetracks.wikipedia import Wikipedia, pick, track_name

@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    monkeypatch.setattr("sharetracks.describe.RETRY_PAUSE", 0)


RESULT = {"type": "web_search_tool_result", "tool_use_id": "s", "content": []}


def text(value, *urls):
    return {"type": "text", "text": value, "citations": [
        {"type": "web_search_result_location", "url": u, "title": "t", "cited_text": "c"} for u in urls]}


def reply(*content, stop="end_turn"):
    return {"content": list(content), "stop_reason": stop, "usage": {"input_tokens": 1, "output_tokens": 1}}


@pytest.fixture
async def claude():
    seen, replies = [], []

    async def handler(r):
        assert r.headers["x-api-key"] == "KEY"
        seen.append(await r.json())
        answer = replies.pop(0)
        return web.json_response(answer if isinstance(answer, dict) else {}, status=200 if isinstance(answer, dict) else answer)

    app = web.Application()
    app.router.add_post("/v1/messages", handler)
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        cfg = Config("1:x", "cid", "PL", descriptions=True, anthropic_key="KEY")
        yield Claude(cfg, http, api=str(server.make_url("")).rstrip("/")), seen, replies


async def test_only_artist_and_title_are_sent(claude):
    describer, seen, replies = claude
    replies.append(reply(RESULT, text("Факт <1>. ", "https://www.example.org/a"), text("Конец.")))
    html = await describer.describe("Nujabes", "Song")
    assert html == ('💡 Факт &lt;1&gt;. Конец.\n*AI, '
                    '<a href="https://www.example.org/a">example.org</a>')
    assert seen[0]["messages"] == [
        {"role": "user", "content": '{"исполнитель": "Nujabes", "название": "Song"}'}]


async def test_paused_search_is_continued(claude):
    describer, seen, replies = claude
    replies += [reply({"type": "server_tool_use", "id": "s"}, stop="pause_turn"),
                reply(RESULT, text("Факт.", "https://a.org/1"))]
    assert "Факт." in await describer.describe("A", "B")
    assert seen[1]["messages"][1]["role"] == "assistant"


async def test_refusal_gives_no_description_and_error_is_temporary(claude):
    describer, _, replies = claude
    replies += [reply(stop="refusal"), 529, 529]
    assert await describer.describe("A", "B") == ""
    with pytest.raises(Busy):
        await describer.describe("A", "B")


@pytest.mark.parametrize("content", [
    [RESULT, text("Красивое, но без источника.")],
    [RESULT, text("НЕТ ДАННЫХ", "https://a.org")],
    [text("Сейчас поищу.", "https://a.org"), RESULT],
    [RESULT, text("Факт.", "http://insecure.org")],
])
def test_unsourced_answers_are_dropped(content):
    assert compose(content) == ""


def test_long_answer_is_cut_at_a_sentence():
    html = compose([RESULT, text("Предложение с фактом. " * 60, "https://a.org")])
    body = html.split("\n")[0]
    assert body.endswith("фактом.") and len(body) <= MAX_CHARS + 2


def page(title, extract, n=1):
    return {"pageid": n, "title": title, "extract": extract, "index": n,
            "fullurl": f"https://en.wikipedia.org/wiki/{n}"}


def answer(value, *used, reason="STOP"):
    value = json.dumps({"text": value, "sources": used})
    return {"candidates": [{"finishReason": reason, "content": {"parts": [
        {"text": "мысли", "thought": True}, {"text": value}]}}], "usageMetadata": {"promptTokenCount": 1}}


@pytest.fixture
async def gemini():
    """Gemini and Wikipedia fakes. `wiki` maps a language to the pages its search returns."""
    seen, replies, wiki = [], [], {}

    async def generate(r):
        assert r.headers["x-goog-api-key"] == "KEY"
        assert r.match_info["call"] == "gemini-3.5-flash-lite:generateContent"
        seen.append(await r.json())
        return web.json_response(replies.pop(0))

    async def search(r):
        assert "(https://example.org)" in r.headers["User-Agent"]
        pages = wiki.get(r.match_info["lang"], [])
        if wiki.pop("busy", None):
            return web.Response(status=429, headers={"Retry-After": "0"})
        if pages == "down":
            return web.Response(status=503)
        if "pageids" in r.query:
            pages = [p | {"extract": p["extract"] + " Подробности."} for p in pages
                     if str(p["pageid"]) == r.query["pageids"]]
        return web.json_response({"query": {"pages": pages}} if pages else {"batchcomplete": True})

    app = web.Application()
    app.router.add_post("/v1beta/models/{call}", generate)
    app.router.add_get("/{lang}/api.php", search)

    async def tavily(r):
        assert r.headers["Authorization"] == "Bearer TV"
        found = wiki.get("web", [])
        wiki["query"] = (await r.json())["query"]
        return web.Response(status=432) if found == "down" else web.json_response({"results": found})

    app.router.add_post("/search", tavily)
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        url = str(server.make_url("")).rstrip("/")
        cfg = Config("1:x", "cid", "PL", descriptions=True, gemini_key="KEY", tavily_key="TV")
        yield Gemini(cfg, http, url, Wikipedia(http, url + "/{lang}/api.php", contact="https://example.org"), WebSearch(http, "TV", url)), seen, replies, wiki


def sent(body):
    return json.loads(body["contents"][0]["parts"][0]["text"])


def found(url, text="Текст"):
    return {"title": "Страница", "url": url, "content": text, "score": 0.9}


async def test_gemini_reads_wikipedia_and_the_web(gemini):
    describer, seen, replies, wiki = gemini
    wiki["ru"] = [page("Nujabes", "Nujabes — японский продюсер.", 1)]
    wiki["en"] = [page("Song (album)", "Song is an album by Other.", 2),
                  page("Song (Nujabes song)", "Song is a single by Nujabes.", 3)]
    wiki["web"] = [found("https://www.a.org/1"), found("http://plain.org"), found("https://b.org/2")]
    replies.append(answer("Факт <1>.", 1, 2, 9))
    html = await describer.describe("Nujabes, MINMI", "Song - Remastered 2011")
    assert html == ('💡 Факт &lt;1&gt;.\n*AI, <a href="https://en.wikipedia.org/wiki/3">Википедия</a>, '
                    '<a href="https://www.a.org/1">a.org</a>')
    data = sent(seen[0])
    assert data["исполнитель"] == "Nujabes, MINMI" and set(data) == {"исполнитель", "название", "источники"}
    assert data["источники"][0] == {
        "номер": 1, "сайт": "Википедия", "о_чём": "трек или одноимённый альбом",
        "текст": "Song is a single by Nujabes. Подробности."}
    assert [s["сайт"] for s in data["источники"]] == ["Википедия", "a.org", "b.org"]
    assert '"Song"' in wiki["query"] and "tools" not in seen[0]


async def test_gemini_writes_even_when_no_source_is_available(gemini):
    describer, seen, replies, wiki = gemini
    wiki["ru"] = wiki["web"] = "down"
    with pytest.raises(Busy):
        await describer.describe("Nujabes", "Song", patient=True)
    replies.append(answer("Разбор стиля."))
    assert await describer.describe("Nujabes", "Song") == "💡 Разбор стиля.\n*AI"
    assert sent(seen[0])["источники"] == []


async def test_busy_wikipedia_is_asked_again(gemini):
    describer, seen, replies, wiki = gemini
    wiki["ru"], wiki["busy"] = [page("Nujabes", "Nujabes — японский продюсер.")], True
    replies.append(answer("Факт.", 1))
    assert "Википедия" in await describer.describe("Nujabes", "Song")


async def test_ignored_sources_are_asked_about_once_more(gemini):
    describer, seen, replies, wiki = gemini
    wiki["ru"] = [page("Nujabes", "Nujabes — японский продюсер.")]
    replies += [answer("Догадка."), answer("Факт.", 1), answer("Догадка."), answer("Стиль.")]
    assert "Факт." in await describer.describe("Nujabes", "Song")
    assert await describer.describe("Nujabes", "Song") == "💡 Стиль.\n*AI"
    assert len(seen) == 4


async def test_wrong_gemini_answers_are_retried(gemini):
    describer, _, replies, _ = gemini
    broken = answer("Факт.")
    broken["candidates"][0]["content"]["parts"][1]["text"] = "не JSON"
    replies += [answer("Фа", reason="MAX_TOKENS"), {"promptFeedback": {}}, answer(" "), broken]
    for _ in range(4):
        with pytest.raises(DescribeError):
            await describer.describe("Nujabes", "Song")


async def test_searches_can_be_switched_off(gemini):
    describer, seen, replies, wiki = gemini
    wiki["ru"], wiki["web"] = [page("Nujabes", "Nujabes — японский продюсер.")], [found("https://a.org")]
    off = Gemini(replace(describer.cfg, wikipedia=False, tavily_key=""), describer.http, describer.api)
    replies.append(answer("Факт."))
    assert await off.describe("Nujabes", "Song") == "💡 Факт.\n*AI"
    assert sent(seen[0])["источники"] == [] and "query" not in wiki


def test_namesakes_on_wikipedia():
    album = page("Кино (альбом)", "Альбом группы Кино.")
    band = page("Кино (группа)", "Кино — советская рок-группа.")
    disambiguation = page("Кино", "Кино: группа, альбом.") | {"pageprops": {"disambiguation": ""}}
    assert pick([disambiguation, album, band], "Кино", "Звезда") == (band, False)
    assert pick([disambiguation, album], "Кино", "Звезда") is None
    record = page("Звезда (альбом)", "Звезда — альбом группы Кино.")
    song = page("Звезда (песня)", "Звезда — песня группы Кино.")
    assert pick([record, band], "Кино", "Звезда") == (record, True)
    assert pick([record, song], "Кино", "Звезда") == (song, True)


def test_track_name_drops_version_notes():
    assert [track_name(t) for t in ("A (feat. B)", "A - Live", "A [Edit]", "(Intro)", "Anti-Hero")] == [
        "A", "A", "A", "(Intro)", "Anti-Hero"]


def test_provider_is_chosen_by_a_setting(monkeypatch):
    for name, value in {"TELEGRAM_BOT_TOKEN": "1:x", "SPOTIFY_CLIENT_ID": "c", "SPOTIFY_PLAYLIST": "a" * 22,
                        "DESCRIPTIONS": "on", "ANTHROPIC_API_KEY": "K"}.items():
        monkeypatch.setenv(name, value)
    for name in ("GEMINI_API_KEY", "DESCRIBE_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        Config.from_env()
    monkeypatch.setenv("GEMINI_API_KEY", "K")
    assert isinstance(make_describer(Config.from_env(), None), Gemini)
    assert Config.from_env().wikipedia
    monkeypatch.setenv("DESCRIBE_WIKIPEDIA", "off")
    assert not Config.from_env().wikipedia
    monkeypatch.setenv("DESCRIBE_PROVIDER", "claude")
    assert isinstance(make_describer(Config.from_env(), None), Claude)
    monkeypatch.setenv("DESCRIPTIONS", "off")
    assert make_describer(Config.from_env(), None) is None
