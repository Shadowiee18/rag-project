"""Invite codes (invites.py): made and revoked by whoever runs the assistant, one per student."""

import pytest

from ragapp import invites, shared_state
from ragapp.invites import Invites
from ragapp.profile_store import ProfileStore


@pytest.fixture
def store(redis_server):
    return Invites(redis_server(decode_responses=True))


def test_a_new_code_is_valid_and_always_names_the_same_student(store):
    code, other = store.create(2)
    assert store.user(code) and store.user(other) and store.user(code) != store.user(other)
    assert store.user(code) == store.user(code)  # typed again (another browser, the extension): the same student


def test_a_code_is_found_however_it_is_typed(store):
    (code,) = store.create(1)
    assert store.user(f"  {code.upper()} ") == store.user(code)
    assert store.user(code.replace("-", "")) == store.user(code)
    assert store.user(code.replace("-", " ")) == store.user(code)


@pytest.mark.parametrize("made_up", [None, "", "not a code", "0000-0000-0000-0000-0000-0000", "x" * 1000])
def test_a_code_that_was_not_made_is_not_valid(store, made_up):
    store.create(1)
    assert store.user(made_up) is None


def test_redis_keeps_only_a_hash_of_each_code(store, redis_server):
    """Reading Redis gives no usable code: a key is the code's SHA-256, and the user id is that hash too."""
    (code,) = store.create(1)
    keys = redis_server(decode_responses=True).keys("*")
    assert keys == [f"ragapp:invite:{store.user(code)}"]
    assert invites.normalise(code) not in str(keys)


def test_codes_are_long_enough_that_guessing_needs_no_limit(store):
    """24 characters of 32 kinds = 120 bits. NIST SP 800-63B: a look-up secret of at least 112 bits may be stored as a
    plain hash, and only one below 64 bits needs a limit on wrong tries."""
    (code,) = store.create(1)
    assert len(invites.normalise(code)) == 24 and len(invites.ALPHABET) == 32


def test_a_revoked_code_stops_working_and_its_profile_is_deleted(store, redis_server):
    code, kept = store.create(2)
    profiles = ProfileStore(redis_server(decode_responses=True))
    profiles.save(store.user(code), "Year2", "2026-27")
    user = store.user(code)
    assert store.revoke(code) is True
    assert store.user(code) is None and profiles.get(user) is None
    assert store.user(kept)
    assert store.revoke(code) is False  # already gone: the command says so


def test_the_command_prints_new_codes_and_revokes_them(redis_server, monkeypatch, capsys):
    client = redis_server(decode_responses=True)
    monkeypatch.setattr(shared_state, "connect", lambda url: client)
    assert invites.main(["create", "3"]) == 0
    codes = capsys.readouterr().out.split()
    assert len(codes) == 3 and all(Invites(client).user(c) for c in codes)
    assert invites.main(["revoke", codes[0], "0000-0000-0000-0000-0000-0000"]) == 1  # one was not a code: fails
    out = capsys.readouterr().out
    assert f"revoked {codes[0]}" in out and "not found 0000-0000-0000-0000-0000-0000" in out
    assert Invites(client).user(codes[0]) is None
