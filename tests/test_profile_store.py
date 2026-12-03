"""The saved profiles: SQLite in a temporary folder, and Redis (a fake one in memory)."""

from concurrent.futures import ThreadPoolExecutor

import fakeredis
import pytest

from ragapp.profile_store import ProfileStore, RedisProfileStore, SavedProfile


@pytest.fixture(params=["sqlite", "redis"])
def store(request, tmp_path):
    if request.param == "sqlite":
        return ProfileStore(tmp_path / "p.sqlite3")
    return RedisProfileStore(fakeredis.FakeRedis(decode_responses=True))


def test_unknown_user_has_no_profile(store):
    assert store.get("nobody") is None


def test_save_then_get(store):
    store.save("u1", "Year2", "2026-27")
    assert store.get("u1") == SavedProfile("Year2", "2026-27")


def test_saving_again_replaces_the_profile(store):
    store.save("u1", "Year2", "2026-27")
    store.save("u1", "Year3", "2027-28")
    assert store.get("u1") == SavedProfile("Year3", "2027-28")


def test_users_are_kept_apart(store):
    store.save("u1", "Year1", "2026-27")
    store.save("u2", "Year3", "2026-27")
    assert store.get("u1").year == "Year1"
    assert store.get("u2").year == "Year3"


def test_profiles_survive_a_restart_and_the_folder_is_created(tmp_path):
    path = tmp_path / "new folder" / "p.sqlite3"
    ProfileStore(path).save("u1", "Year2", "2026-27")
    assert ProfileStore(path).get("u1") == SavedProfile("Year2", "2026-27")


def test_many_requests_at_once(tmp_path):
    """The API serves requests on several threads; each save opens its own connection."""
    store = ProfileStore(tmp_path / "p.sqlite3")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: store.save(f"u{i}", "Year2", "2026-27"), range(50)))
    assert all(store.get(f"u{i}") for i in range(50))


def test_two_api_copies_share_the_profiles_in_redis():
    """A student who saved their year through one copy of the API is known to every other copy."""
    server = fakeredis.FakeServer()
    first, second = (RedisProfileStore(fakeredis.FakeRedis(server=server, decode_responses=True)) for _ in range(2))
    first.save("u1", "Year2", "2026-27")
    assert second.get("u1") == SavedProfile("Year2", "2026-27")
