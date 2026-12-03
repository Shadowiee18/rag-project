# Infrastructure: the docker compose stack and tracing

The commands that start it are in the [main README](../README.md#running-it); this page says what they start and how it is protected.

## What `docker compose up -d` starts

`docker compose up -d` starts Qdrant (dashboard at http://localhost:6333/dashboard, which asks for the API key),
Redis, two copies of the API and an nginx proxy in front of them ([infra/proxy/nginx.conf](proxy/nginx.conf)).
The proxy has the API's ports: https on 127.0.0.1:8443, and plain http on 127.0.0.1:8000, traffic that never leaves this
computer (Qdrant's 6333 and Redis's 6379 are published to this computer only too, for the indexing commands and the
API run outside Docker; each asks its key or password). Over https it sends HSTS (browsers then use only https for the site, for a year). On a server, publish
`443:8443` and `80:8080` instead (8080 only redirects to https) and drop 8000. It sends each request to the next copy (round robin), and looks the
copies up again every 10 seconds in Docker's DNS, so a copy that restarted with a new address is used again without
a reload. Any copy can answer any request: the question limits, answer slots and profiles are in Redis, the index
in Qdrant, and the invite codes in Redis too. If one copy crashes, nginx sends its requests to the
other (only requests not yet sent to the crashed one: a question it was answering fails), and Docker restarts it.
The proxy passes answers through as they stream, and writes no access log (the API logs every request itself,
without addresses). `docker compose logs api` shows both copies' lines, each prefixed with its container
(`api-1`, `api-2`). `/metrics` is not served through the proxy (404): a Prometheus server on compose's network
would scrape each copy at its own address.

**Rate limits at the proxy** ([nginx.conf](proxy/nginx.conf), where the reasoning for each number is): a flood
from one address is refused by nginx, before it costs the two single-process API copies anything. These are not the
students' limits (the API counts those per invite code, [src/ragapp/README.md](../src/ragapp/README.md)). A whole
campus can reach the proxy from one address (NAT), so each limit is sized for a lecture hall of ~200 students at once:

| Route | Requests a second, per address | Burst |
|---|---|---|
| `/ask`, `/ask/stream` | 10 | 50 |
| `/invite-code` | 5 | 50 |
| `/health`, `/health/live` | 1 | 10 |
| everything else (the chat page, `/profile`, `/sign-out`) | 20 | 100 |

and at most 100 requests in progress per address. Within the burst nothing waits; past it nginx answers at once
with 429 (its default is 503, which would say the service is down), `Retry-After: 5` and a JSON `detail` the chat
page and the extension show as they are: "There are too many requests from your network right now. Try again in a
few seconds." The API's own 429s pass through unchanged. The numbers are a judgement, not measured traffic. Checked
with the compose nginx image and a stand-in API (2026-12-04): 80 requests at once to `/ask/stream` gave 52 answers
and 28 refusals; with 125 slow streams held open, 100 went through and 25 got the JSON 429. Floods from many
addresses at once are more than one proxy can stop. Checked on a separate compose project (2026-12-03): 69 requests went 35 / 34 to the two
copies; a study year saved through one was read back the same six times in a row; with
one copy stopped, 12 of 12 requests were answered, and the copy got requests again once restarted. Qdrant's port is open to this computer only, and with the key another program on this computer
cannot read or delete the index either. The key travels unencrypted (plain http inside Docker's network or on this
computer; qdrant-client warns about it once): over a real network Qdrant would need TLS as well. The image
holds only the code and its locked dependencies; compose mounts the model files (`models/`, downloaded once by the
indexing commands in the main README), passes `.env`, and embeds questions with compose's own Ollama (on the CPU; a question is a few words). That
Ollama is healthy only when it holds the embedding model under the ID the live index was built with, and the API
starts only then: another build of the model would give vectors the index does not match, and search would quietly
get worse. The reindex runs on this computer and uses the Ollama app here (port 11434, the GPU), with the same model;
a reindex with a new build of it changes the ID in `docker-compose.yml`. With `LLM_BACKEND=ollama` the answering
model would come from compose's Ollama too, on the CPU: for local answers run the API outside Docker. The API reads no course files: page text,
also the block page with the week plan for the "Student" line, comes from Qdrant. The block page is kept per index
version for a minute, so it is read about once a minute, not for every question; a reindex or an update of the
page reaches it within that minute. In the
container model downloads are switched off (`HF_HUB_OFFLINE=1`). The API loads the keyword and reranker models when it
starts, not on the first question, so missing model files stop the start with an error. `/health` answers 503 until Qdrant has the
collection, Ollama the embedding model and the LLM server the answering model, and
until Redis answers a ping. Its
result is kept 30 seconds and refreshed by one background thread, so a request never waits for a check: a burst of
`/health` calls while a service is down gets the last result at once (with its age, `age_s`) and costs one check,
not a worker thread each. Until the first check is done it answers 503 `{"status": "checking"}`. It also warns
(`checks.calendar.warning`, status still `ok`) from 60 days before `calendar.yaml` runs out (now: 29 August 2027):
after that the assistant knows no weeks or blocks, and the file needs the next academic year. Every container
restarts after a crash (`restart: unless-stopped`); the API starts only once Qdrant's `/readyz` says it can serve searches. Docker's own health
check of the API asks `/health/live`, which only says the API process answers and asks no other service, so the
check never calls the shared LLM server (`/health` does, so it is for people and uptime checks, not a check every 30
seconds). The proxy starts once a copy is healthy. Docker does not restart an unhealthy container (its restart
policy acts only when the process exits), so a copy that hangs without exiting stays in nginx's rotation until it is
restarted by hand; restarting unhealthy containers needs an orchestrator (Kubernetes' liveness probe, for example).

## Hardening, reverse proxy, logs and metrics

**Locked down** (`x-hardened` in [docker-compose.yml](../docker-compose.yml), for every container): if a bug let someone
run commands inside one, they could not change its programs (the file system is read-only; only its volumes and
small in-memory folders are writable), use root's special rights such as changing file owners (all dropped; nginx
gets back the three it needs to run its workers as its own user) or gain them through a setuid program
(`no-new-privileges`). The API and Redis run as ordinary users. Redis gets its password from a config file in memory,
not on its command line, which `ps` on the Docker host shows to every user. Each container has a memory limit, above what it used on the full stack (API 1 GB a copy for 390 MB, Ollama 3 GB for
1.3 GB with the model, Qdrant 2 GB for 110 MB as a reindex writes a second version next to it, Redis 512 MB above its
own 256 MB cap, the proxy 128 MB for 16 MB): one that grows past it is restarted, instead of the computer running out of memory for all of them. `docker compose stop`
gives the API 2 minutes, so the answers in progress finish (the longest takes 105 s; Docker's default 10 s would cut
them off). Images, the base image and CI's actions are pinned by digest or commit: a tag can be pushed again with
other contents. Checked on the full stack (2026-12-03): every service healthy under its limit; writing to `/app`
fails, the API has no capabilities and runs as uid 1000; stopping the API while it answered waited for the answer
(40 s), whose stream ended normally.

**Behind a reverse proxy** (compose's nginx, or one for HTTPS): every request then arrives from the proxy's address,
and the cookie would lose its `Secure` flag. uvicorn
reads the proxy's `X-Forwarded-For` / `X-Forwarded-Proto` headers, but only from the addresses in
`FORWARDED_ALLOW_IPS` (default: `127.0.0.1,::1`). Never `*`: anyone who can reach the API could then send
`X-Forwarded-For` and `X-Forwarded-Proto` and claim any address, or that it came over https. Compose's network has a fixed range, the proxy a fixed
address in it (192.168.233.10, outside the part Docker hands out to the other containers), and the API trusts that
address alone; nginx replaces the header with the address it sees (`$remote_addr`, never appending to what the
client sent), and sends `X-Forwarded-Proto: https` over https, so the cookie is `Secure`. If that range is in use on
your computer (another network, a VPN), change it and the two addresses in docker-compose.yml. Checked (2026-12-03):
a made-up `X-Forwarded-For` through the proxy is ignored, and a container that calls an API copy directly with one is
seen at its own address. For the API run without compose behind another proxy, set it in `.env` to the address
the proxy connects from, as the API sees it. A further proxy in front of compose's nginx would need nginx to trust
and pass on its headers instead.

**Logs** ([logs.py](../src/ragapp/logs.py)): one JSON line per request (method, path, status, milliseconds until the
last byte, so a streamed answer counts in full) and one per answer (streamed or not; done, cancelled or failed; the
seconds of each step; the trace id). `docker compose logs api` shows them; a log collector can count refusals (401,
429, 503) and failures and chart the timings. They hold no question, answer, network address or user id. uvicorn's own
access log is off in the container because it writes the address and the query string.

**Metrics** ([metrics.py](../src/ragapp/metrics.py)): `GET /metrics` gives the running totals in Prometheus' text
format, for a Prometheus server to scrape and chart or alert on: requests by route and status
(`ragapp_requests_total`, `ragapp_request_seconds`), refusals by reason (`ragapp_refusals_total`: 401 without a valid
invite code, 429 for a question limit or a second answer at once, 503 when busy, when the LLM server, Redis, Qdrant or Ollama is down, or past the deadline), answers by how they ended
(`ragapp_answers_total`) and the seconds of each step (`ragapp_answer_seconds`: rewrite, retrieve, generate, total).
Routes are labelled by their template and any other path as `other`, so random paths cannot add series. The counts
are per API process (Prometheus tells processes apart). No user content; still, the proxy answers `/metrics` with
404, so only services on compose's network can read it.

## Tracing (optional): every step of every question in Langfuse

With `TRACING=1` each question becomes one trace: the search queries, the candidate pages and their scores, the
reranked order, the pages the model saw, and every LLM call with its model and token counts, with the time of each
step. An eval run made with tracing on can get its grades attached to each question's trace:
`uv run python evals/push_scores.py <run>` (Claude's correctness, faithfulness and citation grades, whether a right page was in the context, and the rank of
the right page). The spans are plain OpenTelemetry (OTLP
over HTTP), so any compatible backend works; the setup below runs a self-hosted [Langfuse](https://langfuse.com) on
your own PC, because traces contain course page ids.

```
uv run python infra/langfuse/setup.py      # downloads Langfuse's compose file (pinned), writes random secrets
cd infra/langfuse && docker compose up -d  # 6 containers, reachable from this PC only; `docker compose stop`
```

Add the lines of `infra/langfuse/app.env` to `.env`, run a question, and open http://localhost:3000 (the login is
`LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD` in `infra/langfuse/.env`). Questions, queries and answers are
user content and are only recorded with `TRACE_CONTENT=1`; chunk texts never are.

- Langfuse uses about 3 GB of RAM while running. If it is not running, questions still work: the app prints an
  export warning and needs a few seconds more to exit (`TRACING=0` turns it off).
- Keep `infra/langfuse/.env`: its passwords are inside the data volumes. Without it, the only way back is
  `docker compose down -v`, which deletes the stored traces.
