"""Operating the docker compose stack from the computer it runs on: what is done by hand, as one command each.
Only Python's standard library and the `docker` command, so any Python 3.10+ runs it, from the repository's folder:

  python infra/ops.py alerts                the alerts firing now (exit status 1 if any: for a scheduled check)
  python infra/ops.py deploy                build the API and replace its copies one at a time (no request lost)
  python infra/ops.py backups               the Redis backups and Qdrant snapshots there are now, and their offsite copies
  python infra/ops.py restore-redis FILE    put a Redis backup back (stops the API for about a minute)
  python infra/ops.py restore-qdrant NAME   put a Qdrant snapshot back (searches go on meanwhile)

A restore takes the backup from this computer, or else from its offsite copy (infra/backup/offsite.sh).

It runs `docker compose` as you would, so COMPOSE_PROJECT_NAME, COMPOSE_FILE and the .env file apply to it too.
What each command does and why is in infra/README.md ("Monitoring and alerts", "Deploying a new version", "Backups").
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NGINX_RESOLVE_SECONDS = 10  # how often the proxy looks the API copies up again (infra/proxy/nginx.conf, resolver)


def docker(*args: str, capture: bool = False, quiet: bool = False) -> str:
    """Run `docker ARGS` in the repository's folder; raises CalledProcessError if it fails. capture: return what it
    prints; quiet: also hide its errors (for a check that is expected to fail a few times)."""
    result = subprocess.run(["docker", *args], cwd=ROOT, check=True, text=True,
                            stdout=subprocess.PIPE if capture or quiet else None,
                            stderr=subprocess.DEVNULL if quiet else None)
    return result.stdout if capture else ""


def compose(*args: str, capture: bool = False, quiet: bool = False) -> str:
    return docker("compose", *args, capture=capture, quiet=quiet)


def project() -> str:
    """The compose project's name ('rag' for this folder): the prefix of its volumes' names."""
    return json.loads(compose("config", "--format", "json", capture=True))["name"]


def wait_until_served(seconds: float = 60) -> None:
    """Until the proxy reaches an API copy (the proxy's own health check, from inside it, so whatever ports are
    published). A copy that restarted may have a new address, which nginx looks up every 10 s: until then the proxy
    answers 502, although the copy is healthy."""
    for _ in range(int(seconds)):
        try:
            compose("exec", "proxy", "wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8000/health/live", quiet=True)
            return
        except subprocess.CalledProcessError:
            time.sleep(1)
    sys.exit(f"the proxy reached no API copy within {seconds:.0f} s: docker compose ps; docker compose logs proxy api")


def alerts() -> int:
    """Print the alerts that fire now (and those about to: "pending", waiting out their `for`), from Prometheus
    (infra/prometheus/alerts.yml). Asked from inside its container, so whatever ports are published. Returns the exit
    status: 1 while any fires, so a scheduled task (cron, Windows' Task Scheduler) can send mail on it."""
    found = json.loads(compose("exec", "prometheus", "wget", "-q", "-O", "-", "http://127.0.0.1:9090/api/v1/alerts",
                               capture=True))["data"]["alerts"]
    firing = [a for a in found if a["state"] == "firing"]
    for alert in sorted(found, key=lambda a: (a["state"] != "firing", a["labels"]["alertname"])):
        labels, notes = alert["labels"], alert["annotations"]
        print(f"{alert['state'].upper()} {labels['alertname']} ({labels.get('severity', '?')}) since "
              f"{alert['activeAt'][:19]}: {notes.get('summary', '')}")
        print(f"    what to do: {notes.get('action', '')}")
    print(f"{len(firing)} firing, {len(found) - len(firing)} pending" if found else "no alerts")
    return 1 if firing else 0


def containers(service: str) -> list[str]:
    """The ids of the service's running containers."""
    return compose("ps", "--quiet", service, capture=True).split()


def wait_healthy(container: str, seconds: float = 180) -> bool:
    """Until Docker's health check calls the container healthy (True), or unhealthy, or `seconds` pass (False)."""
    for _ in range(int(seconds)):
        status = docker("inspect", "--format", "{{.State.Health.Status}}", container, capture=True).strip()
        if status in ("healthy", "unhealthy"):
            return status == "healthy"
        time.sleep(1)
    return False


def deploy() -> None:
    """Build the API's image and replace each running copy with a new one, one at a time, so that a deploy loses no
    request (`docker compose up` would stop and recreate them all; a rolling update is Swarm's or Kubernetes's).
    For each old copy: start one new copy next to the others, wait until it is healthy and the proxy has looked the
    copies up again, then stop the old one, which takes no new request and finishes the answers it is giving
    (stop_grace_period: up to 2 minutes), and remove it. There is always at least the usual number of copies.
    If a new copy does not become healthy, it is removed and the deploy stops: the copies there are keep answering."""
    compose("build", "api", "qdrant-backup")
    old = containers("api")
    if not old:
        sys.exit("no API copy is running: start the stack first (docker compose up -d)")
    for n, container in enumerate(old, 1):
        before = set(containers("api"))
        compose("up", "--detach", "--no-deps", "--no-recreate", "--scale", f"api={len(before) + 1}", "api")
        new = sorted(set(containers("api")) - before)
        if len(new) != 1 or not wait_healthy(new[0]):
            for failed in new:
                docker("logs", "--tail", "30", failed)
                docker("rm", "--force", failed)
            sys.exit(f"the new copy did not become healthy (its last log lines are above); the deploy stopped "
                     f"with {len(before)} copies answering, {n - 1} of them new")
        time.sleep(NGINX_RESOLVE_SECONDS + 1)  # until the proxy knows the new copy, so it is never left with none
        print(f"copy {n} of {len(old)}: the new one is healthy; stopping the old one", flush=True)
        docker("stop", container, capture=True)  # after its answers in progress (stop_grace_period)
        docker("rm", container, capture=True)
    compose("up", "--detach", "--no-deps", "qdrant-backup")  # the backup service runs the same code: restarted too
    wait_until_served()
    print(f"deployed: {len(old)} new copies", flush=True)


def backups() -> None:
    print("Redis (newest first):", flush=True)
    compose("exec", "redis-backup", "sh", "-c", "ls -1 redis-*.rdb | sort -r")
    print("Qdrant snapshots (newest first):", flush=True)
    compose("exec", "qdrant-backup", "python", "-m", "ragapp.backup", "list")
    print("Offsite copies (newest first):", flush=True)
    compose("exec", "offsite-backup", "sh", "/offsite.sh", "list")


def fetch(kind: str, name: str, volume: str) -> None:
    """Make sure the backup `name` is in its local volume: if it is not (deleted, or the volume lost), copy it back
    from the offsite bucket (infra/backup/offsite.sh fetch), in a one-off container of offsite-backup with the volume
    writable. With its dependencies: a lost redis_backups volume must be made again by redis-backup, not by this
    container, or it would be root's and no later backup could be written (docker-compose.yml, offsite-backup).
    That volume is then the user redis's, so this container (root, with no rights: x-hardened) gets back one right,
    DAC_OVERRIDE, to write into it; only this one-off container, for one file. Exits if the backup is in neither
    place, before anything is stopped."""
    try:
        compose("run", "--rm", "--cap-add", "DAC_OVERRIDE", "--volume", f"{project()}_{volume}:/restore",
                "offsite-backup", "fetch", kind, name)
    except subprocess.CalledProcessError:
        sys.exit(f"no backup named {name}, here or offsite (python infra/ops.py backups)")


def restore_redis(name: str) -> None:
    """Put the Redis backup `name` (from `backups`) back, copied back from offsite first if it is not on this computer
    (fetch). The API copies and the backup service stop first, so nothing
    writes to Redis while it is replaced (the copies finish the answers they are giving: up to 2 minutes), then Redis.
    A one-off container of the redis service loads the backup (infra/backup/redis-restore.sh), then everything starts
    again. Until then students get the proxy's 502: a restore is for when the data is lost or wrong anyway."""
    check_name(name, ".rdb")
    fetch("redis", name, "redis_backups")  # before anything is stopped
    compose("stop", "api", "redis-backup")
    compose("stop", "redis")
    try:
        compose("run", "--rm", "--no-deps",
                "--volume", f"{project()}_redis_backups:/backups:ro",
                "--volume", f"{ROOT / 'infra' / 'backup' / 'redis-restore.sh'}:/restore.sh:ro",
                "--entrypoint", "sh", "redis", "/restore.sh", name)
    finally:  # restored or not (the script then put back what was there), the service runs again
        compose("up", "--detach", "--wait", "redis")
        compose("up", "--detach", "--wait", "--no-recreate", "api", "redis-backup")  # back once healthy again
        wait_until_served()


def restore_qdrant(name: str) -> None:
    """Load the snapshot `name` (copied back from offsite first if it is not on this computer) into a new version of
    the index and point the alias at it (src/ragapp/backup.py)."""
    check_name(name, ".snapshot")
    fetch("qdrant", name, "qdrant_snapshots")
    compose("exec", "qdrant-backup", "python", "-m", "ragapp.backup", "restore", name)


def check_name(name: str, suffix: str) -> None:
    """A backup's file name, no path: it is used in paths inside the containers."""
    if "/" in name or "\\" in name or not name.endswith(suffix) or name.startswith("."):
        sys.exit(f"not a backup's name: {name} (python infra/ops.py backups)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("alerts", help="the alerts firing now (exit status 1 if any)")
    commands.add_parser("deploy", help="build the API and replace its copies one at a time")
    commands.add_parser("backups", help="list the backups")
    commands.add_parser("restore-redis", help="put a Redis backup back").add_argument("file")
    commands.add_parser("restore-qdrant", help="put a Qdrant snapshot back").add_argument("name")
    args = parser.parse_args(argv)
    try:
        if args.command == "alerts":
            sys.exit(alerts())
        elif args.command == "deploy":
            deploy()
        elif args.command == "backups":
            backups()
        elif args.command == "restore-redis":
            restore_redis(args.file)
        else:
            restore_qdrant(args.name)
    except subprocess.CalledProcessError as error:  # docker compose has already printed why
        sys.exit(f"failed: {' '.join(error.cmd)} (exit status {error.returncode})")


if __name__ == "__main__":
    main()
