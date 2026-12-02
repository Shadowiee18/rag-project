"""Signed user ids (ids.py): only the server, with its secret, can make an id the API accepts."""

import pytest

from ragapp.ids import IdSigner

SECRET = "s" * 32


def test_an_id_the_server_made_is_accepted():
    signer = IdSigner(SECRET)
    user = signer.new()
    assert signer.check(user) == user
    assert signer.new() != user  # random: every new id is different


def test_a_changed_random_part_or_signature_is_refused():
    signer = IdSigner(SECRET)
    random_part, signature = signer.new().split(".")
    def changed(text):  # the same text with its first character replaced
        return ("A" if text[0] != "A" else "B") + text[1:]

    assert signer.check(f"{changed(random_part)}.{signature}") is None
    assert signer.check(f"{random_part}.{changed(signature)}") is None


def test_an_id_signed_with_another_secret_is_refused():
    """A new secret (or another server) makes every old id count as none."""
    assert IdSigner("t" * 32).check(IdSigner(SECRET).new()) is None


@pytest.mark.parametrize("value", [None, "", "A" * 22, "x' OR '1'='1", "é" * 22 + "." + "é" * 43, "a.b.c"])
def test_anything_else_is_no_id(value):
    assert IdSigner(SECRET).check(value) is None


def test_a_short_secret_is_refused():
    """A short secret can be guessed by trying; then anyone could sign ids."""
    with pytest.raises(ValueError, match="32"):
        IdSigner("short")
