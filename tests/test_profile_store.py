"""The saved profiles, in Redis (a fake one in memory, a real one in CI)."""

import pytest

from ragapp.profile_store import DAYS, ProfileStore, SavedProfile


@pytest.fixture
def store(redis_server):
    return ProfileStore(redis_server(decode_responses=True))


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


def test_two_api_copies_share_the_profiles(redis_server):
    """A student who saved their year through one copy of the API is known to every other copy."""
    first, second = (ProfileStore(redis_server(decode_responses=True)) for _ in range(2))
    first.save("u1", "Year2", "2026-27")
    assert second.get("u1") == SavedProfile("Year2", "2026-27")


def test_a_profile_lasts_as_long_as_its_cookie_from_the_last_save(store):
    """A browser forgets the cookie after DAYS, so nobody can ask for the profile any more: Redis deletes it then,
    instead of keeping every profile ever made. Saving again (the cookie is set again too) starts the time anew."""
    store.save("u1", "Year2", "2026-27")
    key = store._key("u1")
    store.client.expire(key, 60)
    store.save("u1", "Year2", "2026-27")
    assert store.client.ttl(key) == DAYS * 24 * 3600


def test_delete_removes_the_profile_and_leaves_others(store):
    store.save("u1", "Year2", "2026-27")
    store.save("u2", "Year3", "2026-27")
    store.delete("u1")
    assert store.get("u1") is None and store.get("u2").year == "Year3"
    store.delete("u1")  # deleting twice is fine
