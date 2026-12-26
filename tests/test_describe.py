import pytest
from aiohttp import web
import aiohttp
from aiohttp.test_utils import TestServer

from sharetracks.config import Config
from sharetracks.describe import MAX_CHARS, Claude, DescribeError, OpenAI, compose, compose_inline, make_describer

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
    assert html == ('💡 Факт &lt;1&gt;. Конец.\nНаписал ИИ по источникам: '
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
    replies += [reply(stop="refusal"), 529]
    assert await describer.describe("A", "B") == ""
    with pytest.raises(DescribeError):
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


def output(value, *urls, kind="output_text"):
    return {"type": kind, "text": value, "annotations": [
        {"type": "url_citation", "url": u, "title": "t", "start_index": 0, "end_index": e} for u, e in urls]}


@pytest.fixture
async def openai():
    seen, replies = [], []

    async def handler(r):
        assert r.headers["Authorization"] == "Bearer KEY"
        seen.append(await r.json())
        return web.json_response(replies.pop(0))

    app = web.Application()
    app.router.add_post("/v1/responses", handler)
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        cfg = Config("1:x", "cid", "PL", descriptions=True, describe_provider="openai", openai_key="KEY")
        yield OpenAI(cfg, http, api=str(server.make_url("")).rstrip("/")), seen, replies


async def test_openai_gets_only_the_track_and_answer_keeps_links(openai):
    describer, seen, replies = openai
    url = "https://en.wikipedia.org/wiki/Song_(album)?utm_source=openai"
    note = {"type": "message", "content": [output("Ищу.")]}
    answer = {"type": "message", "content": [
        output(f"Факт <1>. ([wiki]({url})) Конец.", (url, 60))]}
    replies.append({"status": "completed", "output": [note, {"type": "web_search_call"}, answer],
                    "usage": {"input_tokens": 1, "output_tokens": 1}})
    html = await describer.describe("Nujabes", "Song")
    assert html == f'💡 Факт &lt;1&gt;. (<a href="{url}">en.wikipedia.org</a>) Конец.\nНаписал ИИ'
    assert seen[0]["input"] == '{"исполнитель": "Nujabes", "название": "Song"}'
    assert seen[0]["store"] is False and seen[0]["max_tool_calls"] == 2


async def test_openai_unfinished_and_failed_answers(openai):
    describer, _, replies = openai
    replies += [{"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []},
                {"status": "failed", "error": {"code": "server_error"}, "output": []}]
    assert await describer.describe("A", "B") == ""
    with pytest.raises(DescribeError):
        await describer.describe("A", "B")


def test_openai_link_missing_from_the_text_is_added():
    assert compose_inline([output("Факт. Ещё.", ("https://a.org/1", 5))]) == (
        '💡 Факт. (<a href="https://a.org/1">a.org</a>) Ещё.\nНаписал ИИ')


@pytest.mark.parametrize("part", [
    output("Без источника."),
    output("Факт ([x](https://invented.org))."),
    output("Факт.", ("http://insecure.org", 5)),
    output("НЕТ ДАННЫХ", ("https://a.org", 5)),
    {"type": "refusal", "refusal": "no"},
])
def test_openai_unsourced_answers_are_dropped(part):
    assert compose_inline([part]) == ""


def test_openai_long_answer_is_cut_after_a_source():
    url = "https://a.org/1"
    html = compose_inline([output(f"Предложение с фактом. ([a]({url})) " * 60, (url, 5))])
    assert html.split("\n")[0].endswith("</a>)") and html.count("Предложение") > 10


def test_provider_is_chosen_by_a_setting(monkeypatch):
    for name, value in {"TELEGRAM_BOT_TOKEN": "1:x", "SPOTIFY_CLIENT_ID": "c", "SPOTIFY_PLAYLIST": "a" * 22,
                        "DESCRIPTIONS": "on", "DESCRIBE_PROVIDER": "openai", "ANTHROPIC_API_KEY": "K"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        Config.from_env()
    monkeypatch.setenv("OPENAI_API_KEY", "K")
    assert isinstance(make_describer(Config.from_env(), None), OpenAI)
    monkeypatch.setenv("DESCRIBE_PROVIDER", "claude")
    assert isinstance(make_describer(Config.from_env(), None), Claude)
    monkeypatch.setenv("DESCRIPTIONS", "off")
    assert make_describer(Config.from_env(), None) is None
