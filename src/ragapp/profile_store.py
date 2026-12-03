"""Saved student profiles: one per user (study year + the academic year it was given in).

The API uses get(), save() and delete() (a student's "forget me"). They are kept in Redis, shared by every copy of the API; Redis keeps them on disk
too, in its append-only file (docker-compose.yml). A profile lasts as long as the cookie that names it: DAYS from the
last save, after which no browser can ask for it any more, so Redis deletes it.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

DAYS = 400  # the longest browsers keep a cookie (api.py sets the cookie for as long)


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
        key = self._key(user_id)
        with self.client.pipeline() as both:  # one transaction (MULTI/EXEC): never a profile without its expiry
            both.hset(key, mapping={"year": year, "given_in": given_in, "updated_at": _now()})
            both.expire(key, DAYS * 24 * 3600)
            both.execute()

    def delete(self, user_id: str) -> None:
        self.client.delete(self._key(user_id))

    @staticmethod
    def _key(user_id: str) -> str:
        return f"ragapp:profile:{user_id}"
