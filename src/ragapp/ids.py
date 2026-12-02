"""User ids that only this server can make, so the question limits and profiles count only ids it gave out.

There is no login, so a user is a random id: the browser's cookie, or the extension's X-Client-Id header (api.py).
If any random string counted, a script could send a new one with every question and be a new user each time. So
the server signs every id it makes: an id is 16 random bytes plus an HMAC-SHA256 of them under a secret only the
server knows (ID_SECRET), "<random>.<signature>" in URL-safe base64. A client can keep an id and send it back, but
cannot make a new valid one without the secret; the server makes new ids only at a limited rate per network address.
Anything without a valid signature counts as no id at all.

HMAC (Python's hmac module, RFC 2104) is the standard way to sign a message with a shared secret; the check uses
hmac.compare_digest, which takes the same time whether the first or the last character differs, so the time a
check takes does not tell an attacker how much of a guessed signature was right.
"""

import base64
import hashlib
import hmac
import re
import secrets

SIGNED_ID = re.compile(r"[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}")  # 16 random bytes . 32-byte signature, base64url
MIN_SECRET_LENGTH = 32  # characters: secrets.token_urlsafe(32) gives 43, far too many to guess


class IdSigner:
    def __init__(self, secret: str):
        if len(secret) < MIN_SECRET_LENGTH:
            raise ValueError(f"ID_SECRET must be at least {MIN_SECRET_LENGTH} characters: a short one can be "
                             "guessed, and then anyone can make ids the server accepts")
        self._key = secret.encode()

    def new(self) -> str:
        random_part = secrets.token_urlsafe(16)
        return f"{random_part}.{self._sign(random_part)}"

    def check(self, value: str | None) -> str | None:
        """The id if this server made it (with this secret), else None."""
        if not value or not SIGNED_ID.fullmatch(value):
            return None
        random_part, signature = value.split(".")
        return value if hmac.compare_digest(signature, self._sign(random_part)) else None

    def _sign(self, random_part: str) -> str:
        digest = hmac.new(self._key, random_part.encode(), hashlib.sha256).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
