"""infra/ops.py: the `docker compose` commands each operation runs, in order, with docker faked. The operations
themselves were run on a real compose stack (infra/README.md: "Backups", "Deploying a new version")."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("ops", Path(__file__).resolve().parents[1] / "infra" / "ops.py")
ops = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ops)


class FakeCompose:
    """Records each `docker compose` call; `fails` maps the start of a call to how many times it fails first."""

    def __init__(self, monkeypatch, fails: dict[tuple, int] | None = None, outputs: dict[tuple, str] | None = None):
        self.calls: list[tuple] = []
        self.fails = dict(fails or {})
        self.outputs = {("config",): '{"name": "rag"}'} | (outputs or {})
        monkeypatch.setattr(ops, "compose", self)
        monkeypatch.setattr(ops.time, "sleep", lambda seconds: None)

    def __call__(self, *args, capture=False, quiet=False):
        self.calls.append(args)
        for start, times in self.fails.items():
            if args[:len(start)] == start and times:
                self.fails[start] = times - 1
                raise subprocess.CalledProcessError(1, ["docker", "compose", *args])
        return next((out for start, out in self.outputs.items() if args[:len(start)] == start), "")

    def names(self) -> list[str]:
        """Each call as its first 3 words without the options, e.g. 'stop api redis-backup'."""
        names = []
        for call in self.calls:
            words, skip = [], False
            for arg in call:
                if not skip and not arg.startswith("--"):
                    words.append(arg)
                skip = arg in ("--volume", "--entrypoint", "--format", "--scale")  # an option's value
            names.append(" ".join(words[:3]))
        return names


PROBE = "exec proxy wget"  # wait_until_served: through the proxy to a copy


def test_a_redis_restore_stops_every_writer_first_and_waits_until_students_are_served_again(monkeypatch):
    fake = FakeCompose(monkeypatch)
    ops.restore_redis("redis-20261204-030000.rdb")
    assert fake.names() == ["exec redis-backup test", "stop api redis-backup", "stop redis", "config",
                            "run redis /restore.sh", "up redis", "up api redis-backup", PROBE]
    run = fake.calls[4]
    assert "rag_redis_backups:/backups:ro" in run  # the project's volume, by its full name
    assert run[-3:] == ("redis", "/restore.sh", "redis-20261204-030000.rdb")


@pytest.mark.parametrize("name", ["../redis_data/dump.rdb", "redis.conf", "a\\b.rdb"])
def test_only_a_backup_s_file_name_is_accepted(monkeypatch, name):
    fake = FakeCompose(monkeypatch)
    with pytest.raises(SystemExit, match="not a backup's name"):
        ops.restore_redis(name)
    assert fake.calls == []


def test_a_backup_that_is_not_there_stops_nothing(monkeypatch):
    fake = FakeCompose(monkeypatch, fails={("exec", "redis-backup", "test"): 1})
    with pytest.raises(SystemExit, match="no backup named"):
        ops.restore_redis("redis-20990101-000000.rdb")
    assert fake.names() == ["exec redis-backup test"]


def test_a_failed_restore_still_starts_everything_again(monkeypatch):
    """The restore script has put back what was there (redis-restore.sh): the service must run again with it."""
    fake = FakeCompose(monkeypatch, fails={("run",): 1})
    with pytest.raises(subprocess.CalledProcessError):
        ops.restore_redis("redis-20261204-030000.rdb")
    assert fake.names()[-3:] == ["up redis", "up api redis-backup", PROBE]


def test_waiting_for_the_proxy_retries_then_gives_up(monkeypatch):
    fake = FakeCompose(monkeypatch, fails={("exec", "proxy"): 3})
    ops.wait_until_served(seconds=10)
    assert fake.names() == [PROBE] * 4
    FakeCompose(monkeypatch, fails={("exec", "proxy"): 99})
    with pytest.raises(SystemExit, match="reached no API copy within 5 s"):
        ops.wait_until_served(seconds=5)


def test_a_failed_docker_command_ends_with_a_message_not_a_traceback(monkeypatch):
    FakeCompose(monkeypatch, fails={("exec", "qdrant-backup"): 1})
    with pytest.raises(SystemExit, match="^failed: docker compose exec qdrant-backup"):
        ops.main(["restore-qdrant", "x.snapshot"])
