import os
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS people (
    tg_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    spotify_id TEXT UNIQUE,
    access_token TEXT,
    expires_at REAL NOT NULL DEFAULT 0,
    refresh_token TEXT
);
CREATE TABLE IF NOT EXISTS logins (
    state TEXT PRIMARY KEY,
    tg_id INTEGER NOT NULL,
    verifier TEXT NOT NULL,
    created_at REAL NOT NULL
);
-- Hashes of playlist entries already handled. No Spotify content is kept here.
CREATE TABLE IF NOT EXISTS seen (key TEXT PRIMARY KEY);
-- Recent tracks only: Feed.purge() deletes them when the watch period ends.
CREATE TABLE IF NOT EXISTS tracks (
    key TEXT PRIMARY KEY,
    uri TEXT NOT NULL,
    title TEXT NOT NULL,
    artists TEXT NOT NULL,
    url TEXT,
    added_by TEXT,
    seen_at REAL NOT NULL,
    cover TEXT,
    -- NULL: not written yet. Empty: nothing reliable was found.
    description TEXT,
    describe_tries INTEGER NOT NULL DEFAULT 0
);
-- One card per track and person. message_id is NULL until it is delivered.
CREATE TABLE IF NOT EXISTS cards (
    track_key TEXT NOT NULL REFERENCES tracks(key),
    tg_id INTEGER NOT NULL REFERENCES people(tg_id),
    message_id INTEGER,
    sent_at REAL,
    text TEXT,
    liked INTEGER NOT NULL DEFAULT 0,
    reminded INTEGER NOT NULL DEFAULT 0,
    photo INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (track_key, tg_id)
);
"""


class DB:
    def __init__(self, path: str):
        if path != ":memory:":
            # The file holds Spotify tokens, so only the owner may read it.
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        # Databases created by earlier versions.
        self._add_column("tracks", "cover", "TEXT")
        self._add_column("tracks", "description", "TEXT")
        self._add_column("tracks", "describe_tries", "INTEGER NOT NULL DEFAULT 0")
        self._add_column("cards", "photo", "INTEGER NOT NULL DEFAULT 0")

    def _add_column(self, table: str, column: str, kind: str) -> None:
        if column not in {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

    def run(self, sql: str, *args) -> int:
        with self.conn:
            return self.conn.execute(sql, args).rowcount

    def all(self, sql: str, *args) -> list[sqlite3.Row]:
        return self.conn.execute(sql, args).fetchall()

    def one(self, sql: str, *args) -> sqlite3.Row | None:
        return self.conn.execute(sql, args).fetchone()

    def get_meta(self, key: str) -> str | None:
        row = self.one("SELECT value FROM meta WHERE key = ?", key)
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.run("INSERT OR REPLACE INTO meta VALUES (?, ?)", key, value)

    def person(self, tg_id: int) -> sqlite3.Row | None:
        return self.one("SELECT * FROM people WHERE tg_id = ?", tg_id)

    def forget_spotify(self, tg_id: int) -> None:
        """Delete everything we hold about this person's Spotify account."""
        with self.conn as conn:
            conn.execute(
                "UPDATE tracks SET added_by = NULL "
                "WHERE added_by = (SELECT spotify_id FROM people WHERE tg_id = ?)", (tg_id,))
            conn.execute("UPDATE cards SET liked = 0 WHERE tg_id = ?", (tg_id,))
            conn.execute("DELETE FROM logins WHERE tg_id = ?", (tg_id,))
            conn.execute(
                "UPDATE people SET spotify_id = NULL, access_token = NULL, "
                "refresh_token = NULL, expires_at = 0 WHERE tg_id = ?", (tg_id,))

    def linked(self) -> list[sqlite3.Row]:
        return self.all(
            "SELECT * FROM people WHERE active = 1 AND refresh_token IS NOT NULL ORDER BY rowid"
        )
