"""Saved student profiles: one per user (study year + the academic year it was given in).

The API only uses get() and save(). They are kept in Redis, shared by every copy of the API; Redis keeps them on disk
too, in its append-only file (docker-compose.yml).
"""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class SavedProfile:
    year: str      # "Year2"
    given_in: str  # academic year the answer was given in, "2026-27"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProfileStore:
    """One Redis hash per user, "ragapp:profile:<user id>", with the fields year, given_in and updated_at. The client
    must be made with decode_responses=True (shared_state.py), so values come back as text. Saving again replaces the
    fields."""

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
