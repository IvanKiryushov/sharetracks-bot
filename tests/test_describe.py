import pytest
from aiohttp import web
import aiohttp
from aiohttp.test_utils import TestServer

from sharetracks.config import Config
from sharetracks.describe import MAX_CHARS, DescribeError, Describer, compose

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
        yield Describer(cfg, http, api=str(server.make_url("")).rstrip("/")), seen, replies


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
