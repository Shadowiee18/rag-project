"""Invite codes: only a student with a code can use the assistant.

BUas offers no login to connect to, so whoever runs the assistant makes one code per student and hands them out:

    docker compose exec api python -m ragapp.invites create 30      prints 30 new codes, once: keep them
    docker compose exec api python -m ragapp.invites revoke <code>  that code stops working at once

A student types their code once (the chat page keeps it in a cookie, the extension in its settings) and sends it with
every request (api.py). Typed again on another device, the same code is the same student, with the same question
limits and saved year: sharing a code shares one student's limits instead of making more students.

A code works like an API key: 24 random characters from 32 kinds (Crockford's base32: no i, l, o or u, which are
easily misread), so 120 bits. Redis keeps only each code's SHA-256 hash ("ragapp:invite:<hash>"), so whoever reads
Redis learns no usable code; the hash is also the student's id for the limits and the profile. NIST SP 800-63B (rev. 3,
5.1.2.2, look-up secrets): a secret of at least 112 bits may be stored as a plain hash, and only one below 64 bits needs
a limit on wrong tries. Guessing one of 1,000 codes at a million tries a second would take more than 10^19 years.
"""

import argparse
import hashlib
import re
import secrets
import sys
from datetime import datetime, timezone

from ragapp import config
from ragapp.profile_store import ProfileStore

ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"  # Crockford's base32, lower case
LENGTH = 24  # characters: 24 x 5 bits = 120 bits
CODE = re.compile(f"[{ALPHABET}]{{{LENGTH}}}")
KEY_PREFIX = "ragapp:invite:"


def normalise(code: str) -> str:
    """A code as typed ("ABCD-efgh ...") as it is hashed: lower case, without spaces and hyphens."""
    return re.sub(r"[\s-]", "", code).lower()


def _hash(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


class Invites:
    """The codes in the Redis of `client` (made with decode_responses=True, shared_state.py)."""

    def __init__(self, client):
        self.client = client

    def create(self, n: int) -> list[str]:
        """n new codes, as students type them ("abcd-efgh-..."). Only their hashes are kept."""
        codes = ["".join(secrets.choice(ALPHABET) for _ in range(LENGTH)) for _ in range(n)]
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.client.pipeline() as all_codes:
            for code in codes:
                all_codes.set(KEY_PREFIX + _hash(code), created, nx=True)
            all_codes.execute()
        return ["-".join(code[i:i + 4] for i in range(0, LENGTH, 4)) for code in codes]

    def user(self, code: str | None) -> str | None:
        """The student's id (the code's hash) if the code is valid, else None."""
        code = normalise(code or "")
        if not CODE.fullmatch(code):
            return None
        user = _hash(code)
        return user if self.client.exists(KEY_PREFIX + user) else None

    def revoke(self, code: str) -> bool:
        """The code stops working, and the study year saved under it is deleted. False if there was no such code."""
        if not (user := self.user(code)):
            return False
        self.client.delete(KEY_PREFIX + user)
        ProfileStore(self.client).delete(user)
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ragapp.invites", description="Make or revoke invite codes.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("create", help="print new codes (shown only now: keep them)").add_argument("n", type=int)
    commands.add_parser("revoke", help="stop codes from working").add_argument("codes", nargs="+")
    args = parser.parse_args(argv)
    from ragapp import shared_state  # not at the top: shared_state imports this module

    store = Invites(shared_state.connect(config.REDIS_URL))
    if args.command == "create":
        print("\n".join(store.create(args.n)))
        return 0
    missing = 0
    for code in args.codes:
        found = store.revoke(code)
        missing += not found
        print(f"{'revoked' if found else 'not found'} {code}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
