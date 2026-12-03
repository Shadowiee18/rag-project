"""Rebuild the search index without taking search down.

The app searches config.COLLECTION, a Qdrant alias: a name that points at a real collection. A reindex:
1. builds a new version under a new name ('<name>__v20261202-153000'): every chunk with its three vectors (ingest.py);
2. points the alias at it. Qdrant switches an alias atomically, so a search sees the old or the new version, never
   a missing one;
3. deletes the versions that are neither live now nor were live just before (that one stays, for --rollback).
   A build that stopped halfway is never live, so the next reindex deletes it.

An update (--update) changes the live version in place instead: only the pages that changed since it was built or
last updated are embedded again (ingest.update), and search stays up the whole time. It is for changed pages; a new
embedding model, chunk settings that should apply at once, or a new vector layout need a full reindex. A rollback
goes back to the version before the last full reindex, without the updates made since.

The first reindex turns an old plain collection (named like the alias) into an alias. An alias cannot take a
collection's name, so that collection is deleted just before the switch: search is down for that moment, once.

Run:  uv run python -m ragapp.reindex              build, switch
      uv run python -m ragapp.reindex --update     embed only the changed pages into the live version
      uv run python -m ragapp.reindex --rollback   point the alias back at the version before
"""

import argparse
import time

from qdrant_client import QdrantClient
from qdrant_client.models import CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation

from ragapp import config
from ragapp.ingest import build, update
from ragapp.store import get_client, missing_vectors, page_hashes

SEPARATOR = "__"  # '<alias>__<version>'; versions sort by time, so the newest is the last


class ReindexError(Exception):
    """The reindex stopped before switching: the app still searches what it searched before."""


def rebuild(client: QdrantClient, stamp: str) -> None:
    new = f"{config.COLLECTION}{SEPARATOR}{stamp}"
    build(client, new)
    before = _live(client)
    _switch(client, new)
    _delete_versions_except(client, keep={new, before})
    print(f"live: {new}")


def update_live(client: QdrantClient) -> dict[str, int]:
    """Update the version search uses now with the pages that changed (ingest.update)."""
    live = _live(client)
    if live is None:
        raise ReindexError(f"'{config.COLLECTION}' is not an alias yet: run a full reindex first")
    if missing := missing_vectors(client, live):
        raise ReindexError(f"'{live}' has no {', '.join(missing)} vectors: run a full reindex instead")
    stored = page_hashes(client, live)
    if "" in stored.values():  # built before chunks had stable point ids and page hashes: an update would add copies
        raise ReindexError(f"'{live}' was built before page hashes: run a full reindex once, then --update works")
    counts = update(client, live, stored)
    print(f"updated: {live}")
    return counts


def rollback(client: QdrantClient) -> None:
    """Point the alias at the newest version older than the live one."""
    live = _live(client)
    older = [v for v in _versions(client) if live and v < live]
    if not older:
        raise ReindexError(f"no earlier version of '{config.COLLECTION}' to go back to")
    if missing := missing_vectors(client, older[-1]):  # built before the three vectors shared one collection
        raise ReindexError(f"'{older[-1]}' has no {', '.join(missing)} vectors, which search needs; nothing was switched")
    _switch(client, older[-1])
    print(f"live: {older[-1]}")


def _live(client: QdrantClient) -> str | None:
    """The collection the alias points at, if the alias exists."""
    return next((a.collection_name for a in client.get_aliases().aliases if a.alias_name == config.COLLECTION), None)


def _versions(client: QdrantClient) -> list[str]:
    """Every collection built for the alias, oldest first."""
    prefix = config.COLLECTION + SEPARATOR
    return sorted(c.name for c in client.get_collections().collections if c.name.startswith(prefix))


def _switch(client: QdrantClient, collection: str) -> None:
    """Point the alias at `collection`, in one request (atomic)."""
    alias = config.COLLECTION
    if alias in {c.name for c in client.get_collections().collections}:  # the first reindex (see the module docstring)
        print(f"'{alias}' is a plain collection: deleting it to make the name an alias (search is down briefly)")
        client.delete_collection(alias)
    client.update_collection_aliases(change_aliases_operations=[
        DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)),  # no error if there is none
        CreateAliasOperation(create_alias=CreateAlias(collection_name=collection, alias_name=alias)),
    ])


def _delete_versions_except(client: QdrantClient, keep: set) -> None:
    for name in _versions(client):
        if name not in keep:
            print(f"deleting old version '{name}'")
            client.delete_collection(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the search index without taking search down.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rollback", action="store_true", help="point the alias back at the version before")
    action.add_argument("--update", action="store_true", help="embed only the changed pages into the live version")
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        if args.rollback:
            rollback(get_client())
        elif args.update:
            update_live(get_client())
        else:
            rebuild(get_client(), "v" + time.strftime("%Y%m%d-%H%M%S"))
    except ReindexError as error:
        raise SystemExit(f"stopped: {error}") from error
    print(f"done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
