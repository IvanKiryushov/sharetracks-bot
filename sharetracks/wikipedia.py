"""Finds the Wikipedia article about a track, or about its artist."""
import asyncio
import logging
import re
from dataclasses import dataclass

import aiohttp

log = logging.getLogger(__name__)

API = "https://{lang}.wikipedia.org/w/api.php"
MAX_ARTICLE = 12000
MAX_WAIT = 60
# Words that show an article is about music and not about a namesake.
MUSIC = re.compile(
    r"\b(song|single|track|album|instrumental|band|singer|rapper|musician|composer|producer|dj|duo|"
    r"музык|певец|певиц|рэпер|композитор|групп|песн|сингл|альбом|продюсер|диджей|дуэт)", re.I
)
RELEASE = re.compile(r"\b(album|ep|альбом)", re.I)
WORK = re.compile(r"\b(album|ep|song|single|film|альбом|песн|сингл|фильм)", re.I)


@dataclass(frozen=True)
class Article:
    title: str
    url: str
    text: str
    about_track: bool


def simple(name: str) -> str:
    """Lower case letters and digits only, so that punctuation does not matter."""
    return " ".join(re.findall(r"\w+", name.lower().replace("ё", "е")))


def track_name(title: str) -> str:
    """Drop "(feat. X)", "[Live]" and " - Remastered 2011", which articles do not have."""
    return re.sub(r"\s*[(\[].*?[)\]]|\s+-\s.*$", "", title).strip() or title


def pick(pages: list[dict], artist: str, title: str) -> tuple[dict, bool] | None:
    """Choose a page only when it clearly matches. Returns the page and whether it is about the track."""
    main_artist = simple(artist)
    tracks, artists = [], []
    for page in pages:
        intro = page.get("extract") or ""
        if "disambiguation" in page.get("pageprops", {}) or not MUSIC.search(intro[:400]):
            continue
        # "Teardrop (song)" is the name and a note that tells namesakes apart.
        name, note = re.fullmatch(r"(.*?)(?:\s*\(([^)]*)\))?", page["title"]).groups()
        # The intro must name the artist, because many songs share a title.
        if simple(name) == simple(title) != main_artist and f" {main_artist} " in f" {simple(intro)} ":
            tracks.append((bool(RELEASE.search(note or "")), page))
        elif simple(name) == main_artist and not WORK.search(note or ""):
            artists.append((not note, page))
    # A song goes before an album of the same name, "Кино (группа)" before "Кино".
    for found, about_track in ((tracks, True), (artists, False)):
        if found:
            return min(found, key=lambda f: f[0])[1], about_track
    return None


class Wikipedia:
    def __init__(self, http: aiohttp.ClientSession, api: str = API, contact: str = ""):
        self.http, self.api = http, api
        # Wikipedia allows far more requests to bots that say how to reach their owner.
        self.headers = {"User-Agent": f"ShareTracksBot/1.0 ({contact or 'private Telegram bot'}) aiohttp"}

    async def find(self, artists: str, title: str) -> Article | None:
        """The article about the track in Russian or English, else the one about the artist."""
        artist, title = artists.split(", ")[0], track_name(title)
        if not simple(artist) or not simple(title):
            return None
        about_artist = None
        for lang in ("ru", "en"):
            for search in (f"{title} {artist}", artist):
                found = pick(await self._search(lang, search), artist, title)
                if found and found[1]:
                    return await self._article(lang, *found)
                about_artist = about_artist or (found and (lang, *found))
                if found:
                    break
        return await self._article(*about_artist) if about_artist else None

    async def _search(self, lang: str, text: str) -> list[dict]:
        data = await self._get(
            lang, generator="search", gsrsearch=text, gsrlimit=5, prop="extracts|info|pageprops",
            ppprop="disambiguation",
            exintro=1, explaintext=1, exlimit=5, inprop="url",
        )
        pages = data.get("query", {}).get("pages", [])
        return sorted(pages, key=lambda p: p.get("index", 0))

    async def _article(self, lang: str, page: dict, about_track: bool) -> Article:
        data = await self._get(lang, pageids=page["pageid"], prop="extracts", explaintext=1)
        text = data["query"]["pages"][0].get("extract") or page["extract"]
        return Article(page["title"], page["fullurl"], text[:MAX_ARTICLE], about_track)

    async def _get(self, lang: str, **params) -> dict:
        params |= {"action": "query", "format": "json", "formatversion": 2}
        for last_try in (False, True):
            async with self.http.get(self.api.format(lang=lang), params=params, headers=self.headers) as resp:
                after = resp.headers.get("Retry-After", "")
                wait = int(after) if after.isdigit() else 15
                # Wikipedia limits bursts and says how long to wait, usually less than a minute.
                if last_try or resp.status != 429 or wait > MAX_WAIT:
                    if resp.status == 429:
                        log.info("Википедия просит подождать %s с", after or "неизвестно сколько")
                    resp.raise_for_status()
                    return await resp.json()
            await asyncio.sleep(wait + 1)
