"""Snapshots of the search index (backup.py). Qdrant's in-memory mode has no snapshots, so the steps around them run
on it with Qdrant's snapshot calls faked; with TEST_QDRANT_URL (CI's integration job) a snapshot is also made and
restored on the real server. The whole loop (service, volume, a deleted collection restored) was checked in Docker
(infra/README.md, "Backups")."""

import os
import time
from types import SimpleNamespace

import pytest
from qdrant_client import models

from ragapp import backup, config, reindex

ALIAS = "pytest_chunks"


@pytest.fixture
def index(qdrant, monkeypatch):
    """A live version of the index behind the alias, with 3 points. Returns the client."""
    monkeypatch.setattr(config, "COLLECTION", ALIAS)
    qdrant.create_collection(f"{ALIAS}__v1", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT))
    qdrant.upsert(f"{ALIAS}__v1", [models.PointStruct(id=i, vector=[1.0, i]) for i in range(3)])
    reindex.switch(qdrant, f"{ALIAS}__v1")
    return qdrant


class FakeSnapshots:
    """Qdrant's snapshot calls on the in-memory client: each made snapshot is listed until deleted."""

    def __init__(self, client):
        self.made: dict[str, list] = {}
        client.create_snapshot = self.create
        client.list_snapshots = lambda collection: list(self.made.get(collection, []))
        client.delete_snapshot = self.delete

    def create(self, collection, wait=True):
        n = sum(len(s) for s in self.made.values())
        snap = SimpleNamespace(name=f"{collection}-{n}.snapshot", creation_time=f"2026-12-04T10:00:{n:02d}", size=1)
        self.made.setdefault(collection, []).append(snap)
        return snap

    def delete(self, collection, name, wait=True):
        self.made[collection] = [s for s in self.made[collection] if s.name != name]


def test_a_snapshot_is_of_the_live_version_and_only_the_newest_are_kept(index):
    fake = FakeSnapshots(index)
    names = [backup.snapshot(index) for _ in range(backup.KEEP + 2)]
    kept = [s.name for s in fake.made[f"{ALIAS}__v1"]]
    assert sorted(kept) == sorted(names[-backup.KEEP:])  # the oldest two were deleted


def test_without_the_alias_there_is_nothing_to_back_up(qdrant, monkeypatch):
    monkeypatch.setattr(config, "COLLECTION", ALIAS)
    FakeSnapshots(qdrant)
    with pytest.raises(backup.BackupError, match="not an alias"):
        backup.snapshot(qdrant)


def test_snapshots_are_listed_from_disk_newest_first_also_of_deleted_collections(tmp_path):
    """Qdrant's API lists a collection's snapshots only while it exists; the files stay (backup.py)."""
    for age, (collection, name) in enumerate([("gone__v1", "a.snapshot"), (f"{ALIAS}__v2", "b.snapshot")]):
        (tmp_path / collection).mkdir()
        (tmp_path / collection / name).write_bytes(b"x" * 10)
        (tmp_path / collection / (name + ".checksum")).write_text("not a snapshot")
        os.utime(tmp_path / collection / name, (time.time() - 100 + age, time.time() - 100 + age))
    assert backup.snapshots(tmp_path) == [(f"{ALIAS}__v2", "b.snapshot", 10), ("gone__v1", "a.snapshot", 10)]


def test_a_restore_loads_a_new_version_and_points_the_alias_at_it(index, tmp_path):
    """Like a reindex: the old version stays (rollback goes back to it) and the reindex lock is held meanwhile."""
    (tmp_path / "gone__v0").mkdir()
    (tmp_path / "gone__v0" / "old.snapshot").write_bytes(b"x")
    recovered = []

    def recover(collection, location, priority, wait):
        assert index.collection_exists(reindex.lock_name())  # no reindex can run next to it
        recovered.append((collection, location, priority))
        index.create_collection(collection, vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT))

    index.recover_snapshot = recover
    target = backup.restore(index, "old.snapshot", "v2", folder=tmp_path)
    assert target == f"{ALIAS}__v2"
    assert recovered == [(target, "file:///qdrant/snapshots/gone__v0/old.snapshot", models.SnapshotPriority.SNAPSHOT)]
    assert reindex.live_collection(index) == target and index.collection_exists(f"{ALIAS}__v1")
    assert not index.collection_exists(reindex.lock_name())


def test_restoring_a_snapshot_that_is_not_there_changes_nothing(index, tmp_path):
    with pytest.raises(backup.BackupError, match="no snapshot named"):
        backup.restore(index, "missing.snapshot", "v2", folder=tmp_path)
    assert reindex.live_collection(index) == f"{ALIAS}__v1"


def test_failures_are_tried_again_with_doubling_waits_up_to_the_interval_and_a_success_resets_them(monkeypatch):
    """After a restart of the computer Qdrant may need a minute: 5, 10, 20 ... minutes, never more than the interval
    (2 hours here), and after a success the usual interval and, at the next failure, 5 minutes again."""
    results = iter([ConnectionError()] * 6 + ["s1.snapshot", ConnectionError(), "s2.snapshot"])

    def snapshot(client):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 9:
            raise StopIteration

    monkeypatch.setattr(backup, "snapshot", snapshot)
    monkeypatch.setattr(backup, "report", lambda metrics: None)
    with pytest.raises(StopIteration):
        backup.every(None, 2, sleep=sleep)
    minutes = [w / 60 for w in waits]
    assert minutes == [5, 10, 20, 40, 80, 120, 120, 5, 120]


def test_the_schedule_goes_on_after_a_failed_snapshot(monkeypatch, capsys):
    """The service must not stop (and restart in a loop) because Qdrant was down for a moment."""
    results = iter([ConnectionError("Qdrant is down"), "s1.snapshot"])

    def snapshot(client):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            raise StopIteration  # end the endless loop here

    reports = []
    monkeypatch.setattr(backup, "snapshot", snapshot)
    monkeypatch.setattr(backup, "report", reports.append)
    with pytest.raises(StopIteration):
        backup.every(None, 24, sleep=sleep)
    assert waits == [backup.RETRY_FIRST_SECONDS, 24 * 3600]  # a failure is tried again soon, not a day later
    out = capsys.readouterr().out
    assert "snapshot failed: ConnectionError" in out and "qdrant snapshot: s1.snapshot" in out
    assert "next try in 5 minutes" in out
    # at start: how often it runs; then a success only for the snapshot that succeeded (the alert's input)
    assert [set(r) for r in reports] == [{"backup_every_seconds", "backup_started_timestamp_seconds"},
                                         {"backup_last_success_timestamp_seconds", "backup_every_seconds"}]
    assert reports[0]["backup_every_seconds"] == 24 * 3600


def test_a_report_is_one_post_of_gauges_and_a_pushgateway_that_is_down_only_logs(monkeypatch, capsys):
    sent = []

    class Answer:
        def close(self):
            pass

    def urlopen(request, timeout):
        sent.append((request.full_url, request.get_method(), request.data.decode()))
        return Answer()

    monkeypatch.setattr(backup.urllib.request, "urlopen", urlopen)
    backup.report({"backup_last_success_timestamp_seconds": 1.5}, url="http://pg:9091")
    assert sent == [("http://pg:9091/metrics/job/qdrant-backup", "POST",
                     "# TYPE backup_last_success_timestamp_seconds gauge\nbackup_last_success_timestamp_seconds 1.5\n")]

    def refused(request, timeout):
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(backup.urllib.request, "urlopen", refused)
    backup.report({"backup_every_seconds": 1}, url="http://pg:9091")  # no exception: the backups go on
    assert "could not report to the Pushgateway" in capsys.readouterr().out
    backup.report({"backup_every_seconds": 1}, url=None)  # outside compose: nothing to report to


@pytest.mark.skipif(not os.getenv("TEST_QDRANT_URL"), reason="needs a real Qdrant (TEST_QDRANT_URL): no snapshots in memory")
def test_a_snapshot_restores_a_deleted_collection_on_a_real_qdrant(index, tmp_path):
    """The real server: snapshot the live version, delete it (the disaster), restore it from the file Qdrant kept."""
    name = backup.snapshot(index)
    index.delete_collection(f"{ALIAS}__v1")
    (tmp_path / f"{ALIAS}__v1").mkdir()  # what the read-only mount of Qdrant's snapshots folder shows
    (tmp_path / f"{ALIAS}__v1" / name).write_bytes(b"")
    target = backup.restore(index, name, "v2", folder=tmp_path)
    assert index.count(ALIAS).count == 3 and reindex.live_collection(index) == target
