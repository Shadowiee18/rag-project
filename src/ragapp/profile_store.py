"""Saved student profiles: one per user (study year + the academic year it was given in).

The API only uses get() and save() (Profiles). ProfileStore keeps them in a SQLite file: part of Python, fine for
one API process. RedisProfileStore keeps them in Redis (REDIS_URL), shared by several copies of the API; Redis
keeps them on disk too, in its append-only file (docker-compose.yml).
"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class SavedProfile:
    year: str      # "Year2"
    given_in: str  # academic year the answer was given in, "2026-27"


class Profiles(Protocol):
    def get(self, user_id: str) -> SavedProfile | None: ...
    def save(self, user_id: str, year: str, given_in: str) -> None: ...


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProfileStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._run("PRAGMA journal_mode=WAL")  # readers don't wait for a writer
        self._run("CREATE TABLE IF NOT EXISTS profiles ("
                  "user_id TEXT PRIMARY KEY, year TEXT NOT NULL, given_in TEXT NOT NULL, updated_at TEXT NOT NULL)")

    def get(self, user_id: str) -> SavedProfile | None:
        row = self._run("SELECT year, given_in FROM profiles WHERE user_id = ?", (user_id,))
        return SavedProfile(*row) if row else None

    def save(self, user_id: str, year: str, given_in: str) -> None:
        self._run(
            "INSERT INTO profiles (user_id, year, given_in, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET year = excluded.year, given_in = excluded.given_in, "
            "updated_at = excluded.updated_at",
            (user_id, year, given_in, _now()),
        )

    def _run(self, sql: str, params: tuple = ()) -> tuple | None:
        """One connection per call, so requests on different threads never share one; commits on success."""
        with closing(sqlite3.connect(self.path, timeout=5)) as conn, conn:
            return conn.execute(sql, params).fetchone()


class RedisProfileStore:
    """One Redis hash per user, "ragapp:profile:<user id>", with the same fields as a SQLite row. The client must be
    made with decode_responses=True (api.py), so values come back as text. Saving again replaces the fields."""

    def __init__(self, client):
        self.client = client

    def get(self, user_id: str) -> SavedProfile | None:
        year, given_in = self.client.hmget(self._key(user_id), ["year", "given_in"])
        return SavedProfile(year, given_in) if year else None

    def save(self, user_id: str, year: str, given_in: str) -> None:
        self.client.hset(self._key(user_id), mapping={"year": year, "given_in": given_in, "updated_at": _now()})

    @staticmethod
    def _key(user_id: str) -> str:
        return f"ragapp:profile:{user_id}"
