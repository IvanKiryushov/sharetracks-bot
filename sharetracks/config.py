import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

REQUIRED = ("TELEGRAM_BOT_TOKEN", "SPOTIFY_CLIENT_ID", "SPOTIFY_PLAYLIST")
PROVIDER_KEYS = {"gemini": "GEMINI_API_KEY", "claude": "ANTHROPIC_API_KEY"}


def playlist_id(value: str) -> str:
    """Accept a playlist link, a spotify: URI or a bare id."""
    match = re.search(r"(?:playlist[/:]|^)([A-Za-z0-9]{22})(?![A-Za-z0-9])", value.strip())
    if not match:
        raise SystemExit("SPOTIFY_PLAYLIST в файле .env не похож на ссылку на плейлист")
    return match[1]


@dataclass(frozen=True)
class Config:
    telegram_token: str
    client_id: str
    playlist_id: str
    redirect_uri: str = "http://127.0.0.1:8000/callback"
    listen_host: str = "127.0.0.1"
    listen_port: int = 8000
    db_path: str = "sharetracks.db"
    poll_seconds: int = 300
    remind_after_hours: float = 48
    # Likes are checked for this long after a track is posted.
    watch_days: int = 14
    # Track descriptions use a paid API, so they are off by default.
    descriptions: bool = False
    describe_provider: str = "gemini"
    wikipedia: bool = True
    wikipedia_contact: str = ""
    # Without this key Gemini gets no web pages, only Wikipedia.
    tavily_key: str = ""
    gemini_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    anthropic_key: str = ""
    describe_model: str = "claude-opus-5-6"
    describe_per_day: int = 20

    @property
    def local_redirect(self) -> bool:
        return urlsplit(self.redirect_uri).hostname in ("127.0.0.1", "::1")

    @property
    def callback_path(self) -> str:
        return urlsplit(self.redirect_uri).path or "/"

    @classmethod
    def from_env(cls) -> "Config":
        missing = [k for k in REQUIRED if not os.getenv(k)]
        if missing:
            raise SystemExit("Заполните в файле .env: " + ", ".join(missing))

        descriptions = os.getenv("DESCRIPTIONS", "").strip().lower() == "on"
        provider = (os.getenv("DESCRIBE_PROVIDER") or cls.describe_provider).strip().lower()
        if provider not in PROVIDER_KEYS:
            raise SystemExit("DESCRIBE_PROVIDER в файле .env должен быть gemini или claude")
        keys = {name: os.getenv(name, "").strip() for name in PROVIDER_KEYS.values()}
        if descriptions and not keys[PROVIDER_KEYS[provider]]:
            raise SystemExit(f"Для DESCRIPTIONS=on заполните {PROVIDER_KEYS[provider]} в файле .env")

        def get(name: str, default):
            return type(default)(os.getenv(name) or default)

        return cls(
            telegram_token=os.environ["TELEGRAM_BOT_TOKEN"].strip(),
            client_id=os.environ["SPOTIFY_CLIENT_ID"].strip(),
            playlist_id=playlist_id(os.environ["SPOTIFY_PLAYLIST"]),
            redirect_uri=get("SPOTIFY_REDIRECT_URI", cls.redirect_uri),
            listen_host=get("LISTEN_HOST", cls.listen_host),
            listen_port=get("LISTEN_PORT", cls.listen_port),
            db_path=get("DB_PATH", cls.db_path),
            poll_seconds=max(60, get("POLL_SECONDS", cls.poll_seconds)),
            remind_after_hours=float(get("REMIND_AFTER_HOURS", cls.remind_after_hours)),
            descriptions=descriptions,
            describe_provider=provider,
            wikipedia=os.getenv("DESCRIBE_WIKIPEDIA", "").strip().lower() != "off",
            wikipedia_contact=os.getenv("WIKIPEDIA_CONTACT", "").strip(),
            tavily_key=os.getenv("TAVILY_API_KEY", "").strip(),
            gemini_key=keys["GEMINI_API_KEY"],
            gemini_model=get("GEMINI_MODEL", cls.gemini_model),
            anthropic_key=keys["ANTHROPIC_API_KEY"],
            describe_model=get("DESCRIBE_MODEL", cls.describe_model),
            describe_per_day=get("DESCRIBE_PER_DAY", cls.describe_per_day),
        )
