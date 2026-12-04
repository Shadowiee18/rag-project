"""watchdog.py: a copy whose event loop is stuck ends itself (Docker then starts it again). With a real event loop
and thread, and short times; the exit is recorded instead of ending pytest. The restart by Docker was checked with the
API image (infra/README.md, "Restarting a stuck copy")."""

import asyncio
import threading
import time

from fastapi.testclient import TestClient

import ragapp.api as api
from ragapp.watchdog import Watchdog


def run_loop(work, watchdog: Watchdog) -> list[int]:
    """Run `work` on a fresh event loop with the watchdog started; returns the exit codes it asked for."""
    exits = []
    watchdog.exit = exits.append

    async def main():
        heartbeat = watchdog.start()
        await work()
        watchdog.stop()
        heartbeat.cancel()

    asyncio.run(main())
    return exits


def test_a_loop_that_keeps_running_is_left_alone():
    async def busy_but_awake():
        await asyncio.sleep(0.5)  # awaiting: the loop runs other tasks, the heartbeat among them

    assert run_loop(busy_but_awake, Watchdog(stuck_seconds=0.2, beat_seconds=0.02)) == []


def test_a_stuck_loop_ends_the_process():
    async def blocks_the_loop():
        time.sleep(0.5)  # a blocking call on the loop: nothing else runs on it meanwhile

    assert run_loop(blocks_the_loop, Watchdog(stuck_seconds=0.2, beat_seconds=0.02)) == [1]


def test_after_stop_a_slow_shutdown_is_not_taken_for_a_stuck_loop():
    watchdog = Watchdog(stuck_seconds=0.05, beat_seconds=0.01)
    exits = []
    watchdog.exit = exits.append
    thread = threading.Thread(target=watchdog.watch)
    thread.start()
    watchdog.stop()
    thread.join(timeout=1)
    time.sleep(0.1)  # no heartbeat at all now
    assert not thread.is_alive() and exits == []


def test_the_api_starts_the_watchdog_and_stops_it_when_it_stops(monkeypatch, api_redis):
    """The same lifespan the API copies run (models faked, as in test_api)."""
    monkeypatch.setattr(api, "load_bm25", lambda: None)
    monkeypatch.setattr(api, "load_colbert", lambda: None)
    started = []
    monkeypatch.setattr(api.Watchdog, "start", lambda self: started.append(self) or asyncio.create_task(asyncio.sleep(9)))
    with TestClient(api.app) as client:
        assert client.get("/health/live").status_code == 200
        assert len(started) == 1 and not started[0]._stop.is_set()
    assert started[0]._stop.is_set()
