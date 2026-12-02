"""Rebuild the search index without taking search down.

The app searches three names: config.COLLECTION (vectors), BM25_COLLECTION and COLBERT_COLLECTION. They are Qdrant
aliases, names that point at a real collection. A reindex:
1. builds a new version of all three under new names ('<name>__v20261202-153000'): the chunks and their vectors
   (ingest.py), then BM25 and ColBERT from that new collection, so all three get the same point ids;
2. checks the three hold the same chunks (the same point ids). If not, it stops: the app keeps the old version;
3. points the three aliases at the new versions in one request. Qdrant applies it atomically, so a search sees
   either all old or all new collections, never a mix, and never a missing one;
4. deletes the versions that are neither live now nor were live just before (that one stays, for --rollback).
   A build that stopped halfway (or failed the check) is never live, so the next reindex deletes it.

The first reindex turns the old plain collections (named like the aliases) into aliases. An alias cannot take a
collection's name, so those collections are deleted just before the switch: search is down for that moment, once.

Run:  uv run python -m ragapp.reindex              build, check, switch
      uv run python -m ragapp.reindex --rollback   point the aliases back at the version before
"""

import argparse
import time

from qdrant_client import QdrantClient
from qdrant_client.models import CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation

from ragapp import config
from ragapp.bm25 import build as build_bm25
from ragapp.colbert import build as build_colbert
from ragapp.ingest import build as build_dense
from ragapp.store import get_client

SEPARATOR = "__"  # '<alias>__<version>'; versions sort by time, so the newest is the last


class ReindexError(Exception):
    """The reindex stopped before switching: the app still searches what it searched before."""


def aliases() -> list[str]:
    """The names the app searches (config, read at call time)."""
    return [config.COLLECTION, config.BM25_COLLECTION, config.COLBERT_COLLECTION]


def rebuild(client: QdrantClient, stamp: str) -> None:
    dense, keywords, words = (f"{alias}{SEPARATOR}{stamp}" for alias in aliases())
    build_dense(client, dense)
    build_bm25(client, dense, keywords)
    build_colbert(client, dense, words)
    new = dict(zip(aliases(), (dense, keywords, words)))
    check_same_chunks(client, list(new.values()))
    before = _live(client)
    _switch(client, new)
    _delete_versions_except(client, keep={*new.values(), *before.values()})
    print(f"live: {', '.join(new.values())}")


def rollback(client: QdrantClient) -> None:
    """Point every alias at its newest version older than the live one (all three, or none)."""
    live = _live(client)
    earlier = {}
    for alias in aliases():
        older = [v for v in _versions(client, alias) if alias in live and v < live[alias]]
        if not older:
            raise ReindexError(f"no earlier version of '{alias}' to go back to")
        earlier[alias] = older[-1]
    check_same_chunks(client, list(earlier.values()))
    _switch(client, earlier)
    print(f"live: {', '.join(earlier.values())}")


def check_same_chunks(client: QdrantClient, collections: list[str]) -> None:
    """The same point ids in every collection: the ColBERT rerank and the neighbour lookup find each search hit's
    chunk under its id, and a chunk missing there would silently sink to the bottom."""
    first, *others = collections
    expected = _point_ids(client, first)
    for name in others:
        if (ids := _point_ids(client, name)) != expected:
            raise ReindexError(f"'{name}' does not hold the same chunks as '{first}' "
                               f"({len(ids)} vs {len(expected)} points); nothing was switched")


def _point_ids(client: QdrantClient, collection: str) -> set:
    ids, offset = set(), None
    while True:
        batch, offset = client.scroll(collection, limit=10_000, offset=offset, with_payload=False, with_vectors=False)
        ids.update(point.id for point in batch)
        if offset is None:
            return ids


def _live(client: QdrantClient) -> dict[str, str]:
    """alias -> the collection it points at, for the app's aliases that exist."""
    return {a.alias_name: a.collection_name for a in client.get_aliases().aliases if a.alias_name in aliases()}


def _versions(client: QdrantClient, alias: str) -> list[str]:
    """Every collection built for this alias, oldest first."""
    return sorted(c.name for c in client.get_collections().collections if c.name.startswith(alias + SEPARATOR))


def _switch(client: QdrantClient, targets: dict[str, str]) -> None:
    """Point each alias at its new collection, all in one request (atomic)."""
    plain = {c.name for c in client.get_collections().collections}
    for alias in targets:
        if alias in plain:  # the first reindex: the app's name is still a plain collection (see the module docstring)
            print(f"'{alias}' is a plain collection: deleting it to make the name an alias (search is down briefly)")
            client.delete_collection(alias)
    operations = []
    for alias, collection in targets.items():
        operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)))  # no error if none
        operations.append(CreateAliasOperation(create_alias=CreateAlias(collection_name=collection, alias_name=alias)))
    client.update_collection_aliases(change_aliases_operations=operations)


def _delete_versions_except(client: QdrantClient, keep: set[str]) -> None:
    for alias in aliases():
        for name in _versions(client, alias):
            if name not in keep:
                print(f"deleting old version '{name}'")
                client.delete_collection(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the search index without taking search down.")
    parser.add_argument("--rollback", action="store_true", help="point the aliases back at the version before")
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        if args.rollback:
            rollback(get_client())
        else:
            rebuild(get_client(), "v" + time.strftime("%Y%m%d-%H%M%S"))
    except ReindexError as error:
        raise SystemExit(f"stopped: {error}") from error
    print(f"done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
