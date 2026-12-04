"""Backups of the search index: Qdrant snapshots, on a schedule (the qdrant-backup service in docker-compose.yml runs
`python -m ragapp.backup every 24`). Redis has its own service, with Redis's own tool (infra/backup/redis-backup.sh).

A snapshot is one file with a whole collection: its points, vectors, payloads and indexes. Qdrant writes it into its
snapshots folder (the qdrant_snapshots volume, not the data volume), for the collection the alias config.COLLECTION
points at. The KEEP newest are kept, older ones deleted. The index can always be built again from the course pages
(reindex.py), but that needs the pages and the GPU and takes longer the larger the site; a snapshot needs neither.

Qdrant lists a collection's snapshots only while the collection exists, but keeps the files when it is deleted. So
`list` and `restore` read the snapshots folder itself (mounted read-only here, at the same path as in Qdrant): a
deleted collection can still be restored. A reindex deletes an old version's snapshots with the version (reindex.py),
else they would stay on disk with no way left to delete them.

A restore loads a snapshot into a new version of the index ('<alias>__v<time>', as a reindex does) and then points
the alias at it, in one step: searches go on during the restore and see the old or the restored index, never a
mix, and `python -m ragapp.reindex --rollback` goes back to the version before. It holds the reindex lock, so it
never runs next to a reindex.

  python -m ragapp.backup every HOURS    a snapshot now, then one every HOURS (what the service runs)
  python -m ragapp.backup now            one snapshot now
  python -m ragapp.backup list           every snapshot of every version of the index, newest first
  python -m ragapp.backup restore NAME   load the snapshot NAME (from `list`) and point the alias at it

`every` also tells Prometheus' Pushgateway (PUSHGATEWAY_URL, set in docker-compose.yml) when it started, how often it
runs and when its last snapshot succeeded, as the other backup jobs do; an alert fires when that is too long ago
(infra/prometheus/alerts.yml, BackupMissing). Without PUSHGATEWAY_URL it reports nothing.
"""

import argparse
import os
import time
import urllib.request
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import SnapshotPriority

from ragapp import config, reindex

KEEP = 3  # snapshots of the live collection; each is about as large as the collection on disk
SNAPSHOTS_DIR = Path("/qdrant/snapshots")  # Qdrant's snapshots folder, in its container and here (docker-compose.yml)
# Writing or loading a snapshot of a large collection takes minutes; the client's default timeout (5 s) is for searches
TIMEOUT_SECONDS = 1800
PUSHGATEWAY_URL = os.getenv("PUSHGATEWAY_URL")  # e.g. http://pushgateway:9091
JOB = "qdrant-backup"  # its name in the Pushgateway and in the alert
# After a failed snapshot: try again after 5 minutes, then 10, 20, ... never longer than the usual interval. When the
# computer or Docker starts, every container starts at once and Qdrant may not answer yet; waiting the whole interval
# (a day) would skip that day's snapshot.
RETRY_FIRST_SECONDS = 300


class BackupError(RuntimeError):
    pass


def snapshot(client: QdrantClient) -> str:
    """A snapshot of the live collection now, then delete all but the KEEP newest. Returns its name."""
    collection = reindex.live_collection(client)
    if collection is None:
        raise BackupError(f"'{config.COLLECTION}' is not an alias: nothing to back up (run a full reindex first)")
    name = client.create_snapshot(collection, wait=True).name
    for old in _newest_first(client, collection)[KEEP:]:
        client.delete_snapshot(collection, old.name, wait=True)
    return name


def snapshots(folder: Path = SNAPSHOTS_DIR) -> list[tuple[str, str, int]]:
    """(collection, snapshot name, bytes) of every snapshot on Qdrant's disk, newest first, also of collections that
    no longer exist. Qdrant's files are readable by root only, but their names and sizes can be read."""
    files = sorted(folder.glob("*/*.snapshot"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [(f.parent.name, f.name, f.stat().st_size) for f in files]


def restore(client: QdrantClient, name: str, stamp: str, folder: Path = SNAPSHOTS_DIR) -> str:
    """Load the snapshot `name` into a new version '<alias>__<stamp>' and point the alias at it. Returns the version."""
    source = next((collection for collection, snap, _ in snapshots(folder) if snap == name), None)
    if source is None:
        raise BackupError(f"no snapshot named '{name}' (python -m ragapp.backup list)")
    target = f"{config.COLLECTION}{reindex.SEPARATOR}{stamp}"
    with reindex.locked(client):
        # Qdrant reads the file from its own disk; the target collection is created from it
        client.recover_snapshot(target, location=f"file://{SNAPSHOTS_DIR.as_posix()}/{source}/{name}",
                                priority=SnapshotPriority.SNAPSHOT, wait=True)
        reindex.switch(client, target)
    return target


def _newest_first(client: QdrantClient, collection: str) -> list:
    return sorted(client.list_snapshots(collection), key=lambda s: s.creation_time or "", reverse=True)


def report(metrics: dict[str, float], url: str | None = None) -> None:
    """Send `metrics` (gauges) to the Pushgateway for this job. POST: replaces only these metrics of the job, so the
    others it sent stay. A Pushgateway that does not answer is logged, never an error: the backups go on."""
    url = url or PUSHGATEWAY_URL
    if not url:
        return
    body = "".join(f"# TYPE {name} gauge\n{name} {value}\n" for name, value in metrics.items())
    try:
        urllib.request.urlopen(urllib.request.Request(f"{url}/metrics/job/{JOB}", data=body.encode(), method="POST"),
                               timeout=10).close()
    except OSError as error:
        print(f"could not report to the Pushgateway: {error}", flush=True)


def every(client: QdrantClient, hours: float, sleep=time.sleep) -> None:
    """A snapshot now and then every `hours`, forever. A failed one is logged and tried again soon (RETRY_FIRST_SECONDS,
    doubling, at most `hours`): the service must not stop (and restart in a loop) because Qdrant was down for a
    moment, nor skip a day for it. Each success is reported (report), so a failing or stopped job is noticed by the
    alert, not only in the logs."""
    interval = hours * 3600
    report({"backup_every_seconds": interval, "backup_started_timestamp_seconds": time.time()})
    retry = RETRY_FIRST_SECONDS
    while True:
        try:
            print(f"qdrant snapshot: {snapshot(client)}", flush=True)
            # how often again too: a Pushgateway that missed the first report (down, or restarted) has it now
            report({"backup_last_success_timestamp_seconds": time.time(), "backup_every_seconds": interval})
            wait, retry = interval, RETRY_FIRST_SECONDS
        except Exception as error:  # tried again soon; the logs say why this one failed
            wait, retry = min(retry, interval), min(retry * 2, interval)
            print(f"qdrant snapshot failed: {type(error).__name__}: {error}; next try in {wait / 60:.0f} minutes",
                  flush=True)
        sleep(wait)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("every").add_argument("hours", type=float)
    commands.add_parser("now")
    commands.add_parser("list")
    commands.add_parser("restore").add_argument("name")
    args = parser.parse_args()
    client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=TIMEOUT_SECONDS)
    if args.command == "every":
        every(client, args.hours)
    elif args.command == "now":
        print(snapshot(client))
    elif args.command == "list":
        for collection, name, size in snapshots():
            print(f"{name}  {size / 1e6:.0f} MB  ({collection})")
    else:
        target = restore(client, args.name, "v" + time.strftime("%Y%m%d-%H%M%S"))
        print(f"restored {args.name} into '{target}'; '{config.COLLECTION}' now points at it")


if __name__ == "__main__":
    main()
