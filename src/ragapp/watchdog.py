"""An API copy that hangs ends itself, so Docker starts a fresh one.

Docker restarts a container only when its process exits (restart: unless-stopped, docker-compose.yml), never because
its health check fails: that takes Swarm or Kubernetes. A copy whose event loop is stuck (a blocking call on it by
mistake, a deadlock) answers nothing, not even /health/live, but keeps running, so it would stay broken until someone
restarts it by hand. The common fix, an "autoheal" container that restarts unhealthy containers, needs the Docker
socket, which gives full control of the computer (root): one bug there and every container is exposed.

So each copy checks itself. A task on the event loop notes the time every BEAT_SECONDS; a thread checks that note. If
it is older than STUCK_SECONDS, nothing on the loop has run for that long: the thread logs it and ends the process
(os._exit: a stuck loop cannot run a clean shutdown). Docker then starts the copy again, and the proxy sends new
requests to the other copies meanwhile. Answers in progress on the stuck copy were stuck anyway.

Not covered: worker threads that hang while the loop runs. Every call they make has a timeout (Redis 2 s, Qdrant 5 s,
the LLM the question's deadline), and a full thread pool under load is busy, not sick, so restarting then would only
cut answers off.
"""

import asyncio
import os
import threading
import time

from ragapp import logs

STUCK_SECONDS = 60  # nothing on the loop for this long; every slow step (LLM, search) runs off the loop, in threads
BEAT_SECONDS = 1.0


class Watchdog:
    def __init__(self, stuck_seconds: float = STUCK_SECONDS, beat_seconds: float = BEAT_SECONDS,
                 clock=time.monotonic, exit=os._exit):
        self.stuck_seconds, self.beat_seconds, self.clock, self.exit = stuck_seconds, beat_seconds, clock, exit
        self.last_beat = clock()
        self._stop = threading.Event()

    async def heartbeat(self) -> None:
        """Runs on the event loop until cancelled: each beat says the loop still runs."""
        while True:
            self.last_beat = self.clock()
            await asyncio.sleep(self.beat_seconds)

    def stuck_for(self) -> float:
        """Seconds since the last beat."""
        return self.clock() - self.last_beat

    def watch(self) -> None:
        """Runs in its own thread until stop(): ends the process once the loop has been stuck STUCK_SECONDS."""
        while not self._stop.wait(self.beat_seconds):
            if (seconds := self.stuck_for()) > self.stuck_seconds:
                logs.log.error("event loop stuck for %.0f s: ending this process, Docker starts it again", seconds)
                self.exit(1)
                return

    def start(self) -> asyncio.Task:
        """From the running event loop (the API's lifespan): the heartbeat task and the watching thread."""
        self.last_beat = self.clock()
        threading.Thread(target=self.watch, name="watchdog", daemon=True).start()
        return asyncio.create_task(self.heartbeat())

    def stop(self) -> None:
        """The API is shutting down: stop watching first, so a slow shutdown is never taken for a stuck loop."""
        self._stop.set()
