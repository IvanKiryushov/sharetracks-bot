import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

REQUIRED = ("TELEGRAM_BOT_TOKEN", "SPOTIFY_CLIENT_ID", "SPOTIFY_PLAYLIST")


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
        )
