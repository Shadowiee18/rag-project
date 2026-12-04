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
                skip = arg in ("--volume", "--entrypoint", "--format", "--scale", "--cap-add")  # an option's value
            names.append(" ".join(words[:3]))
        return names


PROBE = "exec proxy wget"  # wait_until_served: through the proxy to a copy


def test_a_redis_restore_stops_every_writer_first_and_waits_until_students_are_served_again(monkeypatch):
    fake = FakeCompose(monkeypatch)
    ops.restore_redis("redis-20261204-030000.rdb")
    assert fake.names() == ["config", "run offsite-backup fetch", "stop api redis-backup", "stop redis", "config",
                            "run redis /restore.sh", "up redis", "up api redis-backup", PROBE]
    assert "rag_redis_backups:/restore" in fake.calls[1]  # writable: a backup only offsite is copied back into it
    assert "--no-deps" not in fake.calls[1]  # redis-backup first: a lost volume is made again as the user redis's
    assert fake.calls[1][2:4] == ("--cap-add", "DAC_OVERRIDE")  # so root may write into the user redis's volume
    assert fake.calls[1][-3:] == ("fetch", "redis", "redis-20261204-030000.rdb")
    run = fake.calls[5]
    assert "rag_redis_backups:/backups:ro" in run  # the project's volume, by its full name
    assert run[-3:] == ("redis", "/restore.sh", "redis-20261204-030000.rdb")


@pytest.mark.parametrize("name", ["../redis_data/dump.rdb", "redis.conf", "a\\b.rdb"])
def test_only_a_backup_s_file_name_is_accepted(monkeypatch, name):
    fake = FakeCompose(monkeypatch)
    with pytest.raises(SystemExit, match="not a backup's name"):
        ops.restore_redis(name)
    assert fake.calls == []


def test_a_backup_that_is_not_there_stops_nothing(monkeypatch):
    """Neither on this computer nor offsite (offsite.sh fetch exits 1): nothing is stopped."""
    fake = FakeCompose(monkeypatch, fails={("run", "--rm", "--cap-add", "DAC_OVERRIDE", "--volume", "rag_redis_backups:/restore"): 1})
    with pytest.raises(SystemExit, match="no backup named .*, here or offsite"):
        ops.restore_redis("redis-20990101-000000.rdb")
    assert fake.names() == ["config", "run offsite-backup fetch"]


def test_a_qdrant_restore_first_makes_sure_the_snapshot_is_in_qdrant_s_folder(monkeypatch):
    """A snapshot only offsite is copied back into Qdrant's snapshots volume, where backup.py's restore reads it."""
    fake = FakeCompose(monkeypatch)
    ops.restore_qdrant("study__v1-123.snapshot")
    assert fake.names() == ["config", "run offsite-backup fetch", "exec qdrant-backup python"]
    assert "rag_qdrant_snapshots:/restore" in fake.calls[1]
    assert fake.calls[1][-3:] == ("fetch", "qdrant", "study__v1-123.snapshot")
    with pytest.raises(SystemExit, match="not a backup's name"):
        ops.restore_qdrant("../storage/x.snapshot")


def test_a_failed_restore_still_starts_everything_again(monkeypatch):
    """The restore script has put back what was there (redis-restore.sh): the service must run again with it."""
    fake = FakeCompose(monkeypatch, fails={("run", "--rm", "--no-deps", "--volume", "rag_redis_backups:/backups:ro"): 1})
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
    FakeCompose(monkeypatch, fails={("exec", "qdrant-backup"): 1})  # the snapshot is there; loading it fails
    with pytest.raises(SystemExit, match="^failed: docker compose exec qdrant-backup"):
        ops.main(["restore-qdrant", "x.snapshot"])


# ---------------------------------------------------------------- deploy: one copy at a time


class FakeStack:
    """`docker compose` and `docker` for a deploy: the running API copies, each new one healthy unless told otherwise.
    `events` is what happened, in order."""

    def __init__(self, monkeypatch, copies: int = 2, unhealthy: bool = False):
        self.running = [f"old{i}" for i in range(copies)]
        self.unhealthy, self.events, self.made = unhealthy, [], 0
        monkeypatch.setattr(ops, "compose", self.compose)
        monkeypatch.setattr(ops, "docker", self.docker)
        monkeypatch.setattr(ops.time, "sleep", lambda seconds: self.events.append(f"wait {seconds}"))

    def compose(self, *args, capture=False, quiet=False):
        if args[:2] == ("ps", "--quiet"):
            return "\n".join(self.running)
        if args[0] == "up" and "--scale" in args:
            assert "--no-recreate" in args and "--no-deps" in args  # never touches the old copies or other services
            wanted = int(args[args.index("--scale") + 1].split("=")[1])
            while len(self.running) < wanted:
                self.made += 1
                self.running.append(f"new{self.made}")
                self.events.append(f"start new{self.made}")
            return ""
        self.events.append(" ".join(a for a in args if not a.startswith("--")))
        return ""

    def docker(self, *args, capture=False, quiet=False):
        if args[0] == "inspect":
            return "unhealthy" if self.unhealthy else "healthy"
        if args[0] in ("stop", "rm"):
            self.events.append(f"{args[0]} {args[-1]}")
            if args[0] == "rm":
                self.running.remove(args[-1])
        return ""


def test_a_deploy_starts_a_new_copy_before_it_stops_an_old_one(monkeypatch):
    stack = FakeStack(monkeypatch, copies=2)
    ops.deploy()
    seen = ops.NGINX_RESOLVE_SECONDS + 1
    assert stack.events == ["build api qdrant-backup",
                            "start new1", f"wait {seen}", "stop old0", "rm old0",
                            "start new2", f"wait {seen}", "stop old1", "rm old1",
                            "up qdrant-backup", "exec proxy wget -q -O /dev/null http://127.0.0.1:8000/health/live"]
    assert stack.running == ["new1", "new2"]


def test_a_new_copy_that_is_not_healthy_stops_the_deploy_and_the_old_copies_keep_answering(monkeypatch):
    stack = FakeStack(monkeypatch, copies=2, unhealthy=True)
    with pytest.raises(SystemExit, match="did not become healthy.*2 copies answering, 0 of them new"):
        ops.deploy()
    assert stack.running == ["old0", "old1"] and "stop old0" not in stack.events


def test_a_deploy_needs_a_running_stack(monkeypatch):
    FakeStack(monkeypatch, copies=0)
    with pytest.raises(SystemExit, match="no API copy is running"):
        ops.deploy()


# ---------------------------------------------------------------- alerts


ALERTS = """{"status": "success", "data": {"alerts": [
  {"labels": {"alertname": "CalendarEndingSoon", "severity": "warning"}, "state": "pending",
   "activeAt": "2027-07-01T10:00:00.000Z", "annotations": {"summary": "calendar.yaml ends in 59 days", "action": "add"}},
  {"labels": {"alertname": "RedisDown", "severity": "critical"}, "state": "firing",
   "activeAt": "2026-12-04T10:00:00.000Z", "annotations": {"summary": "An API copy cannot reach Redis", "action": "ps"}}
]}}"""


def test_alerts_lists_the_firing_ones_first_and_exits_1_while_any_fires(monkeypatch, capsys):
    fake = FakeCompose(monkeypatch, outputs={("exec", "prometheus"): ALERTS})
    with pytest.raises(SystemExit) as ended:
        ops.main(["alerts"])
    assert ended.value.code == 1
    assert fake.names() == ["exec prometheus wget"]  # from inside its container, whatever ports are published
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("FIRING RedisDown (critical) since 2026-12-04T10:00:00: An API copy cannot reach Redis")
    assert lines[2].startswith("PENDING CalendarEndingSoon") and lines[-1] == "1 firing, 1 pending"


def test_no_alerts_exit_0(monkeypatch, capsys):
    FakeCompose(monkeypatch, outputs={("exec", "prometheus"): '{"data": {"alerts": []}}'})
    with pytest.raises(SystemExit) as ended:
        ops.main(["alerts"])
    assert ended.value.code == 0 and capsys.readouterr().out == "no alerts\n"
