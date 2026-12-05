# Infrastructure: the docker compose stack and tracing

The commands that start it are in the [main README](../README.md#running-it); this page says what they start and how it is protected.

## What `docker compose up -d` starts

`docker compose up -d` starts Qdrant (dashboard at http://localhost:6333/dashboard, which asks for the API key),
Redis, two copies of the API and an nginx proxy in front of them ([infra/proxy/nginx.conf](proxy/nginx.conf)), plus
Prometheus with the alert rules, and Alertmanager that mails them to an inbox ([Monitoring and alerts](#monitoring-and-alerts)), and two backup services with a copy of
each backup in object storage ([Backups](#backups)). Day-to-day work on the running stack (deploy a new version, list or restore backups, see the
alerts) is one command each in [infra/ops.py](ops.py): only Python's standard library and `docker`.
The proxy has the API's ports: https on 127.0.0.1:8443, and plain http on 127.0.0.1:8000, traffic that never leaves this
computer (Qdrant's 6333 and Redis's 6379 are published to this computer only too, for the indexing commands and the
API run outside Docker; each asks its key or password). Over https it sends HSTS (browsers then use only https for the site, for a year). On a server,
[docker-compose.prod.yml](../docker-compose.prod.yml) publishes 443 and 80 instead, drops 8000 and has nginx get its
certificate itself ([On a server](#on-a-server-https-with-a-certificate-nginx-gets-itself)). It sends each request to the next copy (round robin), and looks the
copies up again every 10 seconds in Docker's DNS, so a copy that restarted with a new address is used again without
a reload. Any copy can answer any request: the question limits, answer slots and profiles are in Redis, the index
in Qdrant, and the invite codes in Redis too. If one copy crashes, nginx sends its requests to the
other (only requests not yet sent to the crashed one: a question it was answering fails), and Docker restarts it.
The proxy passes answers through as they stream, and writes no access log (the API logs every request itself,
without addresses). `docker compose logs api` shows both copies' lines, each prefixed with its container
(`api-1`, `api-2`; after a deploy the numbers go up). `/metrics` is not served through the proxy (404): compose's
Prometheus reads each copy at its own address on compose's network.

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
indexing commands in the main README), passes `.env`, and embeds questions with compose's own Ollama copies (on the CPU; a question is a few words): `EMBEDDERS` copies
behind a small nginx (`embedder`, infra/embedder/nginx.conf) that gives each question to the least busy one, as
each embeds one request at a time ([loadtest/README.md](../loadtest/README.md), "Load test 3"). Each
Ollama copy is healthy only when it holds the embedding model under the ID the live index was built with, and the API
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
policy acts only when the process exits), so a copy whose event loop hangs ends itself and is started again
([Restarting a stuck copy](#restarting-a-stuck-copy)).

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
access log is off in the container because it writes the address and the query string. Docker keeps at most 5 files
of 10 MB per container (`x-logging` in docker-compose.yml) and deletes the oldest: its default on Linux keeps every
line until the disk is full. Checked (2026-12-04): a container that wrote 100 MB of log lines kept 34 MB of them.

**Metrics** ([metrics.py](../src/ragapp/metrics.py)): `GET /metrics` gives the running totals in Prometheus' text
format, for a Prometheus server to scrape and chart or alert on: requests by route and status
(`ragapp_requests_total`, `ragapp_request_seconds`), refusals by reason (`ragapp_refusals_total`: 401 without a valid
invite code, 429 for a question limit or a second answer at once, 503 when busy, when the LLM server, Redis, Qdrant or Ollama is down, or past the deadline), answers by how they ended
(`ragapp_answers_total`) and the seconds of each step (`ragapp_answer_seconds`: rewrite, retrieve, generate, total).
Routes are labelled by their template and any other path as `other`, so random paths cannot add series. The counts
are per API process (Prometheus tells processes apart). Five more values are read when Prometheus asks, not counted
as requests come in, so an alert on them fires before any student asks: `ragapp_redis_up`, the day's budget
(`ragapp_server_questions_counted` of `ragapp_server_questions_per_day`, one Redis GET per scrape; left out, not 0,
when Redis does not answer), `ragapp_llm_down` (this copy's breaker is open) and `ragapp_calendar_days_left`. No user
content; still, the proxy answers `/metrics` with 404, so only services on compose's network can read it.

## Monitoring and alerts

Prometheus ([infra/prometheus](prometheus/prometheus.yml)) asks Docker's DNS for every API copy every 15 s and reads
each one's `/metrics` on compose's network, keeps 30 days of it (at most 1 GB), and checks the alert rules in
[alerts.yml](prometheus/alerts.yml). The UI is at http://localhost:9092 (this computer only: it has no login).

| Alert | When | Severity |
|---|---|---|
| `ApiCopyDown` | a copy has not answered `/metrics` for 2 minutes | warning: the others answer |
| `NoApiCopy` | no copy answers for 1 minute (also when none is running) | critical |
| `RedisDown` | a copy cannot reach Redis for 1 minute: every question gets 503 | critical |
| `LlmServerDown` | a copy's breaker was open, or a question got 503 because the LLM server failed, in the last 5 minutes | critical |
| `ManyQuestionsRefused` | more than 1 in 10 questions got 503 over 10 minutes (at least 20 questions), for 5 minutes | warning |
| `AnswersFailing` | an answer or request failed with an error that is not an outage (a 500, an answer that could not be finished: a bug, an expired key, a missing collection) in the last 10 minutes | warning |
| `DailyBudgetNearlyUsed` | 80% of the server's questions a day are used | warning |
| `CalendarEndingSoon` | `calendar.yaml` ends in less than 60 days (as `/health`'s warning), for an hour | warning |
| `BackupMissing` | a backup job (`redis-backup`, `qdrant-backup`, `offsite-backup`) has had no success for two of its intervals ([Backups](#is-a-backup-failing)) | warning |
| `BackupsUnwatched` | no backup job has reported to the Pushgateway for 30 minutes, so `BackupMissing` could not fire | warning |

Each says what is wrong and what to do (its `action`). 429s are left out of `ManyQuestionsRefused`: they are each
student's own limits doing their job. The LLM alert needs questions to notice anything: when nobody asks, nobody
waits. The rules have their own tests, run with Prometheus' `promtool` ([alerts_test.yml](prometheus/alerts_test.yml):
made-up values minute by minute, and the alerts each rule must give, or not, at each time):

```
docker compose run --rm --no-deps --entrypoint promtool prometheus test rules /etc/prometheus/alerts_test.yml
```

and pytest checks that every metric a rule names is one the API exports (a renamed metric would leave its alert
silent forever) and that every alert has a promtool test.

`python infra/ops.py alerts` prints what fires now (and what is about to, still waiting out its `for`), each with
what to do, and ends with exit status 1 while anything fires, so a scheduled task can send mail on it.
Checked on a separate compose project (2026-12-04): Prometheus found both copies and read the five gauges from each;
with Redis stopped, `RedisDown` was pending after 20 s and firing after about 100 s (the 1 minute of `for`, plus
the 15 s steps of scraping and checking), `ops.py alerts` then exited 1, and the alert was gone 35 s after Redis was
back. Prometheus used 30 MB. A rule changed by mistake (the budget's 0.8 made 0.9) fails the promtool tests.
### Who is told: Alertmanager, by mail

Prometheus sends every alert that fires to Alertmanager ([alertmanager.yml](alertmanager/alertmanager.yml)), which
mails a person, and mails again when the alert is over ("RESOLVED"), so nobody keeps fixing what fixed itself. The
route is by `severity`:

| | `critical`: students get no answers now | `warning`: they will not soon |
|---|---|---|
| to | `on-call@rag.test` | `team@rag.test` |
| first mail | 10 s after it fires (`group_wait`) | 1 minute after, so one mail tells every alert of its kind |
| next mail of the group (another copy, resolved) | within 1 minute | within 10 minutes |
| again while it lasts | every hour | once a day |

Alerts are grouped by name: two API copies down is one mail that lists both. Each mail has the alert's summary and
its `action`, with links to Alertmanager (http://localhost:9093: what was sent, and silences, to stop the mails for
a known problem while it is fixed) and to the rule's graph in Prometheus.

On this computer the mail goes to **Mailpit**, a stand-in inbox in compose: it takes every mail over SMTP and sends
none on; read them at http://localhost:8025. Mail rather than a webhook into a chat because the receiver Alertmanager
uses here (`email_configs`, SMTP) is the one a real deployment uses: only the address of the mail server and the
recipients change, no code. A webhook receiver would have needed a small program of our own here and a different
one (Slack, Teams) in production. Both pages have no login, so they are published to this computer only.

To check the config and the route an alert takes:

```
docker compose run --rm --no-deps --entrypoint amtool alertmanager check-config /etc/alertmanager/alertmanager.yml
docker compose exec alertmanager amtool config routes test --config.file=/etc/alertmanager/alertmanager.yml severity=critical
```

The second prints `on-call` (and `team` for `severity=warning`). pytest checks that every severity a rule gives has
its receiver, that every receiver also mails "resolved", and that critical mails wait less than warnings.

Checked on a separate compose project (2026-12-04): `promtool check config` and `amtool check-config` pass. With
Redis stopped, the mail `[FIRING:1] RedisDown (critical)` reached `on-call@rag.test` in Mailpit 95 s later (the
1 minute of `for`, the 15 s steps of scraping and checking, and the 10 s `group_wait`), with the summary and the
action in it; `[RESOLVED] RedisDown (critical)` came 56 s after Redis was back. A made-up warning
(`amtool alert add`) reached `team@rag.test` 59 s after it was sent. Alertmanager used 14 MB, Mailpit 25 MB.

**What only a real deployment would prove.** That the mail reaches a person: a real mail server (in
alertmanager.yml, `smtp_smarthost` with `smtp_auth_username`, `smtp_auth_password_file` and
`smtp_require_tls: true`), real addresses, and that its mails are not taken for spam. And that someone is told when
the alerting itself is down: if Prometheus, Alertmanager or the whole computer stops, nothing fires and no mail
comes, which looks the same as all being well. The usual answer is a "dead man's switch": a rule that always fires,
sent to an outside service that warns when it stops arriving. That needs a service outside this computer, so it is
not here.

## Restarting a stuck copy

Docker restarts a container only when its process exits, never because its health check fails (that takes Swarm
or Kubernetes). The usual fix, an "autoheal" container that restarts unhealthy containers, needs the Docker socket,
which gives full control of the computer: one bug there and every container is exposed. So each API copy checks
itself ([watchdog.py](../src/ragapp/watchdog.py)): a task on the event loop notes the time every second, and a thread
checks it. After 60 s without a note, nothing has run on the loop (a blocking call on it by mistake, a deadlock): the
thread logs it and ends the process, and Docker starts the copy again while the proxy sends new requests to the
others. Every slow step (search, the LLM) runs in threads, off the loop, so 60 s is never normal. Not covered: worker
threads that hang while the loop runs; every call they make has a timeout, and a full thread pool under load is
busy, not sick, so restarting then would only cut answers off. Checked (2026-12-04) with the API image and Docker's
restart policy: a container that blocked its loop ended itself after 4 s (with a 3 s limit for the check) and Docker
started it again, three times in 20 s.

A restart also had to work for the containers that do not run as root: Docker mounts a `tmpfs` folder world-writable
when a container is created but root-only when it restarts, so Redis (the user `redis`) could not write its config
after any restart and restarted forever (seen 2026-12-04). Its `tmpfs` and the API's now say `mode=1777`.

## Deploying a new version

`docker compose up -d --build` stops each API copy and starts a new one in its place: requests sent meanwhile fail.
Compose has no rolling update (that is Swarm's `update_config`), so `python infra/ops.py deploy` does one by hand:

1. build the image;
2. for each running copy: start one more copy (`docker compose up --scale api=<n+1> --no-recreate`, which leaves the
   running ones alone), wait until Docker calls it healthy, wait 11 s more so the proxy (which looks the copies up
   every 10 s) knows it, then stop the old copy, which takes no new request and finishes its answers (up to 2
   minutes), and remove it. There are never fewer copies than before;
3. restart the backup service (same code), and wait until the proxy reaches a copy.

A new copy that does not become healthy is removed (its last log lines are printed) and the deploy stops; the
copies there are keep answering. While a copy starts, its health check runs every 2 s (`start_interval`), not every
30 s, so a new copy counts as healthy within seconds. Checked (2026-12-04) on a compose stack with a changed image
and steady traffic through the proxy (8 requests a second): the deploy took 46 s and all 440 requests were answered,
both copies on the new image; the same traffic during `docker compose up -d --force-recreate api` got 502 for 86 of
176 requests. Changes to the other services (Redis, Qdrant, the proxy) still need `docker compose up -d`, which
restarts them.

## On a server: HTTPS with a certificate nginx gets itself

On this computer the proxy uses the certificate files in `infra/proxy/certs`. On a server,
[docker-compose.prod.yml](../docker-compose.prod.yml) changes only the proxy:

- it publishes 443 (https) and 80, and no 8000. Port 80 is for two things only: the certificate authority's
  http-01 check, and a redirect to https;
- nginx gets the certificate itself from an ACME server (Let's Encrypt by default) for the name in `ACME_DOMAIN`,
  renews it by itself and uses the new one from the next connection, without a reload;
- it needs no certificate files to start. Until the first certificate is there, https connections fail and port 80
  still answers.

```bash
# in .env, besides the settings in the README: the server's name (its DNS A record must point at the server)
ACME_DOMAIN=study.example.com
# first Let's Encrypt's staging server, which has no weekly limits (its certificates are not trusted by browsers):
ACME_DIRECTORY=https://acme-staging-v02.api.letsencrypt.org/directory
COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml   # so every docker compose command uses both files
```

Then `docker compose up -d`. To switch from staging to Let's Encrypt itself, remove the `ACME_DIRECTORY` line, then
run `docker compose rm -sf proxy`, `docker volume rm <project>_acme_state` and `docker compose up -d`. The volume
keeps the account and the certificate of the server they came from, and a staging certificate must not be served.

**How it works.** The nginx image already used here comes with nginx's own ACME module
([nginx-acme](https://github.com/nginx/nginx-acme)). [nginx.conf](proxy/nginx.conf) loads it and includes the
certificate settings from `/etc/nginx/tls/`. On this computer that is [tls-files.conf](proxy/tls-files.conf), the two
files. On a server, the nginx image fills `ACME_DOMAIN` and `ACME_DIRECTORY` into the templates in
[proxy/acme](proxy/acme) at each start: an `acme_issuer` and `acme_certificate` with `ssl_certificate
$acme_certificate`. The module asks for the certificate at start. It answers the http-01 check on port 80 before any
other rule (so the redirect does not get in its way), and renews the certificate when the ACME server suggests
(ACME Renewal Info), or else after 2/3 of its life. The account and the certificate are kept in the `acme_state`
volume, so a restart reuses them instead of asking again. Let's Encrypt allows 5 certificates for the same names a
week. nginx's main process reads them back at start: it runs as root but without root's rights (x-hardened), and the
workers wrote the files readable by their own user only. So on a server the proxy gets one more right,
`DAC_READ_SEARCH` (read any file, not write). Without it, every restart asked for a new certificate (seen in the test
below).

**Why this and not certbot.** A certbot (or lego) container next to nginx would need a shared folder, a first
certificate before nginx can start (or a stand-in one), and a way to make nginx reload after each renewal. The module
needs none of that, and no new image. Caddy has ACME built in too, but it would replace nginx and the rate limits
in nginx.conf.

### Testing it here: Pebble in place of Let's Encrypt

[infra/acmetest](acmetest/compose.yml) runs the production setup against [Pebble](https://github.com/letsencrypt/pebble),
Let's Encrypt's own small ACME server for tests. It is a project of its own (`ragapp-acmetest`), with another subnet
and other ports (28443 for 443, 28080 for 80), so it runs next to the stack. Pebble checks the http-01 challenge as
Let's Encrypt does: an http request to the name, on port 80 of the proxy. The name, `rag.test`, is a network alias of
the proxy, standing in for DNS. Pebble's certificates last 5 minutes, so a renewal is seen within minutes. Only Pebble,
the proxy and the API copies run; the API needs nothing else for `/health/live`.

```bash
# a throwaway env file (no secrets: the API copies only answer /health/live)
QDRANT_API_KEY=x  REDIS_PASSWORD=x  OFFSITE_SECRET_KEY=x  MODELS_DIR=<the folder with the model files>
ACME_DOMAIN=rag.test  ACME_DIRECTORY=https://pebble:14000/dir  ACME_CA_FILE=/etc/nginx/pebble/pebble.minica.pem

docker tag <the API image> ragapp-acmetest-api
docker compose -f docker-compose.yml -f docker-compose.prod.yml -f infra/acmetest/compose.yml --env-file <file> up -d proxy
curl --cacert pebble.minica.pem https://localhost:25000/roots/0 > root.pem   # Pebble's CA, new at each start
curl --cacert root.pem --resolve rag.test:28443:127.0.0.1 https://rag.test:28443/health/live
... down -v   # removes the project and its volumes
```

`pebble.minica.pem` (the CA of Pebble's own https) is in the Pebble image (`/test/certs`). Results (2026-12-04):

- **Issued:** the proxy was healthy 7 s after `up`, and the certificate was issued in the same seconds. An https
  request to `/health/live` with only Pebble's CA trusted got 200 (checked with OpenSSL and with curl), with HSTS. With
  another CA trusted, the connection was refused. Port 80 answered `308 https://rag.test/...`.
- **Renewed:** a 5-minute certificate was replaced by a new one 2/3 of the way through its life (twice: 22:03 → 22:05,
  22:12 → 22:15). The proxy served it from the next connection, with no reload or restart (restart count 0).
  `nginx -s reload` kept serving the certificate.
- **Kept across restarts:** with a 1-hour certificate, a recreated proxy served the stored certificate from its first
  second, and Pebble got only a renewal-info request, no new order. Before `DAC_READ_SEARCH` was added, the same
  test served no certificate for its first seconds and placed a new order.
- **Starts without certificates:** with the `acme_state` volume deleted and Pebble stopped, the proxy was healthy
  after 9 s. Port 80 redirected, and https handshakes failed (one log line each, "cannot load certificate"). 44 s
  after Pebble was started again, the module's own retry got the certificate.
- The proxy used 17 MB (limit 128 MB).

**What only a real deployment would prove.** A public domain whose DNS points at the server. Port 80 reachable from
the internet: Let's Encrypt checks from several places, and a firewall, a cloud security group or a provider that
blocks port 80 makes every check fail (the module then tries again after about 1 minute, 10 minutes, 100 minutes,
then daily). Let's Encrypt's limits: 5 certificates for the same names a week, and failed checks count too, so try
staging first. And IPv6: if the name has an AAAA record, Let's Encrypt checks over IPv6, which this test does not
cover.

## Backups

The invite codes exist only in Redis (as hashes; each code is printed once), so a lost volume or a `FLUSHALL` would
lock every student out until new codes are handed out. The append-only file survives a restart, not that.

| | Redis | Qdrant (the index) |
|---|---|---|
| service | `redis-backup` ([redis-backup.sh](backup/redis-backup.sh), the Redis image) | `qdrant-backup` ([backup.py](../src/ragapp/backup.py), the API image) |
| how | `redis-cli --rdb`: Redis writes a snapshot of one moment (a fork, so it keeps answering) and sends it | Qdrant's snapshot API, of the collection the alias points at |
| when | at start and every `BACKUP_EVERY_HOURS` (24, in `.env`) | the same |
| kept | 14, in the `redis_backups` volume | 3, in the `qdrant_snapshots` volume |
| restore | `python infra/ops.py restore-redis <file>`: the API stops (19 s in the check below) | `python infra/ops.py restore-qdrant <name>`: searches go on |
| copy off the disk | `offsite-backup`: the 60 newest, in an S3 bucket ([below](#copies-off-the-datas-disk-object-storage-s3)) | the same, the 7 newest |

`python infra/ops.py backups` lists both. A failed backup is logged and tried again soon: after 5 minutes, then 10,
20, ... never longer than the interval, and the usual interval again after a success. When the computer or Docker
starts, Docker starts every container at once (`depends_on` orders only `docker compose up`), so Redis or Qdrant may
not answer the first try: seen 2026-12-04, when Qdrant's first snapshot after Docker restarted got "Connection
refused" and would otherwise have waited a day. Checked in a separate compose project: both backup services started
while Redis and Qdrant were stopped, logged "failed; next try in 5 minutes", and made their backup 5 minutes later
(Redis and Qdrant were back after 44 s). If it keeps failing, an alert says so
([Is a backup failing?](#is-a-backup-failing)).

- **Redis restore.** Redis's own RDB file is readable by the user `redis` only, so the backup asks Redis over the
  network instead of copying the file. A restore stops the API copies and the backup service (nothing writes
  meanwhile), then Redis, and a one-off Redis container loads the file ([redis-restore.sh](backup/redis-restore.sh)).
  With the append-only file on, Redis loads only that file at start and starts empty if there is none (checked), so
  it starts once with it off, which loads the backup, and then switches it on, which writes a new one from what it
  holds (Redis's documented way from RDB to AOF). What was there is moved aside (`before-restore-<time>` in Redis's
  volume), and put back if the restore fails. Everything then starts again, and the command returns once the proxy
  reaches a copy.
- **Qdrant restore.** The snapshot is loaded into a new version of the index and the alias then points at it, as a
  reindex does, under the reindex lock: a search sees the old or the restored index, and
  `python -m ragapp.reindex --rollback` goes back. Qdrant lists a collection's snapshots only while the collection
  exists, but keeps the files after it is deleted, so the list is read from its snapshots folder (mounted read-only):
  a deleted collection can be restored. A reindex deletes an old version's snapshots with it, else they would stay
  with no way left to delete them. The index could also be rebuilt from the course pages, but that needs the pages,
  the GPU (9.4 minutes for this index; much longer for a large site).

Checked (2026-12-04) on a compose stack: after `FLUSHALL` an invite code got 401; `restore-redis` took 19 s and the
code answered 200 as soon as it returned. A broken backup file left Redis as it was (a key written just before was
still there). Deleting the live Qdrant collection and restoring its snapshot brought back every point and the alias.

### Copies off the data's disk: object storage (S3)

Both kinds of backup above are written to volumes on the same disk as the data: they help against a deleted key, a
bad reindex or a broken volume, not against a lost disk or computer. So `offsite-backup`
([offsite.sh](backup/offsite.sh), with [rclone](https://rclone.org)) copies every new backup to an S3 bucket within
15 minutes, and a restore can take it from there.

- **Only adds.** `rclone copy` uploads what the bucket does not have and never deletes there (not `rclone sync`,
  which would mirror a deletion). A backup deleted here, by the local retention, by mistake or with its whole
  volume, keeps its copy.
- **Its own retention, per kind.** The bucket keeps the 60 newest Redis backups (`OFFSITE_KEEP_REDIS`: 60 days,
  against 14 here; a few KB to MB each) and the 7 newest index snapshots (`OFFSITE_KEEP_QDRANT`: a week, against 3
  here; each is the whole index, 480 MB on 2026-12-04, so 60 would be about 29 GB), and deletes older ones. A count,
  not an age: if the backups stop, the last good copies are not deleted for being old. It never deletes the copy of a
  backup still on this computer: one older than the bucket's newest (a snapshot kept with an older index version)
  would otherwise be deleted there and uploaded again at every round.
- **Restore from the copy.** `python infra/ops.py restore-redis <file>` and `restore-qdrant <name>` first make sure
  the backup is in its local volume; if it is not, a one-off `offsite-backup` container copies it back from the
  bucket into the volume, and the restore goes on as above. A name in neither place stops before anything is.
  `python infra/ops.py backups` lists the copies too.
- **Who owns a new volume.** The first container to mount a new volume sets its owner. If the rclone container
  (root) made a lost `redis_backups` again, it would stay root's and every later Redis backup would fail with
  "Permission denied" (seen in the check below). So `offsite-backup` starts after `redis-backup`, whose image makes
  the volume the user `redis`'s, also for the one-off container of a restore. That container, root with every right
  dropped like all the others, then may not write into the user `redis`'s folder: it alone gets one right back,
  `DAC_OVERRIDE` (write whoever owns the folder), for the one file it copies back.

On this computer the bucket is **MinIO** in compose (`offsite`, no published port), the same image as tracing's
Langfuse uses, so nothing more to download; it speaks the S3 API that rclone uses for any provider. It needs one
more secret in `.env`, `OFFSITE_SECRET_KEY` (its password, and the key rclone signs with). For a bucket elsewhere,
set in `.env` `OFFSITE_S3_ENDPOINT` (e.g. `https://s3.eu-central-1.amazonaws.com`), `OFFSITE_S3_PROVIDER` (rclone's
name: `AWS`, `Wasabi`, ...), `OFFSITE_BUCKET`, `OFFSITE_ACCESS_KEY` and `OFFSITE_SECRET_KEY`; the `offsite` service is
then not needed.

Checked on a separate compose project (2026-12-04), with a small index (5 points) and an invite code:

- both kinds were in the bucket within seconds of `offsite-backup` starting;
- with every container that mounts `redis_backups` removed and the volume deleted, `FLUSHALL` made the code answer
  401; `restore-redis` copied the backup back from the bucket and restored it in 28 s, and the code answered 200;
  the new volume was the user `redis`'s and the next backup was written into it;
- with Qdrant's snapshot files deleted and the live collection dropped, `restore-qdrant` copied the snapshot back
  and loaded it: 5 points, and the alias pointed at the new version;
- a name in neither place: "no backup named ..., here or offsite", exit status 1, nothing stopped;
- one round with `OFFSITE_KEEP=2` deleted the two oldest of four Redis copies and kept the Qdrant snapshot; with
  `OFFSITE_KEEP_REDIS=1`, a backup still here from October next to two November copies whose backups were gone:
  the round deleted the two November copies and kept the newest and the October one, and the next round deleted
  and uploaded nothing;
- MinIO used 75 MB; rclone, between rounds, under 1 MB;
- the first runs of that check found two faults, now fixed: the volume, made again by the restore's rclone
  container, was root's, so every later Redis backup failed ("Permission denied"); with `redis-backup` first, the
  copy back into the now `redis`-owned volume failed the same way until the one-off container got `DAC_OVERRIDE`.
  After a plain start with a new volume, too, it is `redis`'s and the backup is written.

**What only a real deployment would prove.** That the copy is really somewhere else: here the MinIO's volume is on
the same disk, so this checks the copying, the retention and the restore from a copy, not the distance. With a real
provider, also that the upload of a large snapshot finishes within the 15 minutes (or the next round goes on), what it
costs, and that its credentials are kept as safely as the others. A server would also give the copier a key that can
add objects but not delete them, with the bucket's own lifecycle rule doing the retention and versioning or object
lock on, so that someone who takes over the server cannot delete the copies too; here one key does both.

### Is a backup failing?

A backup that fails is logged and tried again, but nobody reads the logs: the alerts must say so. The backup jobs are
loops, not servers, so Prometheus cannot ask them; each sends its state to Prometheus' **Pushgateway** (in compose, no
published port), where Prometheus reads it: when the job started, how often it runs (`backup_every_seconds`), and
when its last run succeeded. `redis-backup.sh` and `offsite.sh` send it with `wget`, `backup.py` with Python's
standard library; a Pushgateway that does not answer is logged and the backups go on.

- **`BackupMissing`**: the last success is more than two of the job's own intervals ago (48 hours for the daily
  backups, 30 minutes for the copy every 15). One rule for every job, with no number per job: a job that runs more
  or less often reports so itself. One missed run is allowed; two are not. A job that never succeeded counts from its
  start, and one that stopped (crashed, or its container is gone) stops reporting successes, so it fires too.
- **`BackupsUnwatched`**: no job has reported at all for 30 minutes (the Pushgateway is down, or lost what it kept),
  because then `BackupMissing` could not fire. The Pushgateway keeps what it was sent in its volume, and the jobs
  send how often they run with every success too, so a restart of it forgets nothing for long.

Both are warnings (students are not affected now) and mailed like the others. promtool tests both: a daily job that
fails after a success (nothing at 47 hours, the alert at 49), one that succeeds daily (never), one every 15 minutes
that never succeeded (after 30 minutes), and no job at all. Checked on a separate compose project (2026-12-04), with
the copy every minute instead of every 15: all three jobs reported; with MinIO stopped, every round failed, and the
mail `[FIRING:1] BackupMissing` for `offsite-backup` reached `team@rag.test` 177 s later ("no successful backup for
2m 12s"); with MinIO back, the next round succeeded within a minute and
`[RESOLVED] BackupMissing` came 9 min 48 s later (warnings are mailed in groups every 10 minutes). After a restart
of the Pushgateway every job's state was still there. It used 6 MB.

Not covered: a job that never started at all (not even once) is not in the Pushgateway, so only its missing
`docker compose ps` line shows it; and a backup that "succeeds" but is empty or broken (the restores above are tested
by hand, not on a schedule).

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
