"""Web search through Tavily: finds pages about a track for Gemini to read."""
from dataclasses import dataclass
from urllib.parse import urlsplit

import aiohttp

from .wikipedia import track_name


@dataclass(frozen=True)
class Page:
    title: str
    url: str
    text: str

    @property
    def site(self) -> str:
        return urlsplit(self.url).hostname.removeprefix("www.")


class WebSearch:
    def __init__(self, http: aiohttp.ClientSession, key: str, api: str = "https://api.tavily.com"):
        self.http, self.key, self.api = http, key, api

    async def find(self, artists: str, title: str) -> list[Page]:
        query = f'{artists.split(", ")[0]} "{track_name(title)}" song meaning style production interview'
        async with self.http.post(
            f"{self.api}/search",
            json={"query": query, "search_depth": "basic", "max_results": 5},
            headers={"Authorization": f"Bearer {self.key}"},
        ) as resp:
            resp.raise_for_status()
            results = (await resp.json()).get("results", [])
        return [
            Page(r.get("title") or "", r["url"], r["content"][:2500])
            for r in results
            if r.get("content") and r["url"].startswith("https://") and urlsplit(r["url"]).hostname
        ]
