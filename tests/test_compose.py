"""docker-compose.yml runs two copies of the API behind one proxy (a config check; infra/README.md shows them
running). Both copies share Redis and Qdrant, so the proxy may send any request to either."""

import ipaddress
import json
import re
from pathlib import Path

import yaml

from ragapp import config

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]
PROXY_CONF = (ROOT / "infra" / "proxy" / "nginx.conf").read_text(encoding="utf-8")
TLS_FILES = (ROOT / "infra" / "proxy" / "tls-files.conf").read_text(encoding="utf-8")


def setting(name: str) -> str:
    """The value of the nginx directive `name` (comments left out)."""
    lines = [line.split("#")[0].strip() for line in PROXY_CONF.splitlines()]
    return next(line.split(None, 1)[1].rstrip(";") for line in lines if line.split(None, 1)[:1] == [name])


def test_two_api_copies_are_reached_only_through_the_proxy():
    assert SERVICES["api"]["deploy"]["replicas"] == 2
    assert "ports" not in SERVICES["api"]  # two copies cannot both take port 8000, and none is reached directly
    assert set(SERVICES["proxy"]["ports"]) == {"127.0.0.1:8000:8000", "127.0.0.1:8443:8443"}
    assert SERVICES["proxy"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_the_proxy_spreads_requests_over_every_copy_and_sees_new_ones():
    """`api` resolves to every copy; `resolve` looks the name up again, so a restarted copy's new address is used."""
    assert setting("server") == "api:8000 resolve"
    assert setting("resolver").startswith("127.0.0.11 ")  # Docker's DNS on compose's network
    assert setting("proxy_pass") == "http://api"


def test_a_copy_that_is_gone_costs_a_request_seconds_not_a_minute():
    """A stopped or restarted copy's old address answers nothing until `resolve` drops it. nginx waits proxy_connect_timeout
    for it (60 s by default) before it tries the other copy; on compose's network a connection takes milliseconds."""
    assert int(setting("proxy_connect_timeout").rstrip("s")) <= 3


def test_the_client_address_the_api_trusts_is_set_by_the_proxy_alone():
    """The API trusts X-Forwarded-For (FORWARDED_ALLOW_IPS) as the client's address. The proxy must replace
    the header with the address it sees: appending ($proxy_add_x_forwarded_for) would keep what the client wrote."""
    assert re.findall(r"proxy_set_header X-Forwarded-For (\S+);", PROXY_CONF) == ["$remote_addr"]


def test_the_api_trusts_forwarded_headers_from_the_proxy_s_address_only():
    """Not from every container on compose's network ("*"): the proxy has a fixed address, outside the range Docker
    hands out to the other containers, so no other container can get it."""
    network = ipaddress.ip_network(COMPOSE["networks"]["default"]["ipam"]["config"][0]["subnet"])
    others = ipaddress.ip_network(COMPOSE["networks"]["default"]["ipam"]["config"][0]["ip_range"])
    proxy = ipaddress.ip_address(SERVICES["proxy"]["networks"]["default"]["ipv4_address"])
    assert proxy in network and proxy not in others and others.subnet_of(network)
    assert SERVICES["api"]["environment"]["FORWARDED_ALLOW_IPS"] == str(proxy)


def test_the_proxy_serves_https_and_tells_browsers_to_keep_using_it():
    """HTTPS on 8443 with the certificate in infra/proxy/certs (README "Running it"); HSTS only on https responses (a
    browser ignores it over http, RFC 6797). Plain http stays on this computer only (127.0.0.1:8000)."""
    assert "listen 8443 ssl;" in PROXY_CONF
    # where the certificate comes from: these files here, ACME on a server (docker-compose.prod.yml)
    assert re.search(r"listen 8443 ssl;\s+include /etc/nginx/tls/server\.conf;", PROXY_CONF)
    assert "ssl_certificate     /etc/nginx/certs/fullchain.pem;" in TLS_FILES
    assert "ssl_certificate_key /etc/nginx/certs/privkey.pem;" in TLS_FILES
    assert "./infra/proxy/tls-files.conf:/etc/nginx/tls/server.conf:ro" in SERVICES["proxy"]["volumes"]
    assert setting("ssl_protocols") == "TLSv1.2 TLSv1.3"
    assert re.search(r"map \$scheme \$hsts \{\s*https +\"max-age=\d{8,}\";\s*default +\"\";\s*\}", PROXY_CONF)
    assert setting("add_header") == "Strict-Transport-Security $hsts always"
    assert "127.0.0.1:8443:8443" in SERVICES["proxy"]["ports"] and "127.0.0.1:8000:8000" in SERVICES["proxy"]["ports"]
    assert "./infra/proxy/certs:/etc/nginx/certs:ro" in SERVICES["proxy"]["volumes"]


def test_plain_http_from_outside_is_sent_to_https():
    """On a server, port 80 (8080 in the container) only redirects; 308 keeps a POST a POST."""
    assert "listen 8080;" in PROXY_CONF and "return 308 https://$host$request_uri;" in PROXY_CONF


def test_answers_stream_through_the_proxy_and_are_not_cut_off():
    assert setting("proxy_buffering") == "off"  # each answer line as soon as it is written
    longest = config.ANSWER_DEADLINE_SECONDS + config.QUESTION_EMBED_TIMEOUT  # as the answer slot (shared_state.py)
    assert int(setting("proxy_read_timeout").rstrip("s")) > longest


def test_redis_has_a_memory_cap_and_refuses_writes_past_it_instead_of_dropping_keys():
    """Without a cap Redis grows until the machine runs out of memory. Past the cap it must refuse writes (the API
    answers 503), not evict keys: evicting a limit's window would hand out its questions again."""
    command = SERVICES["redis"]["command"][-1]
    assert re.search(r"--maxmemory \d+mb", command) and "--maxmemory-policy noeviction" in command


def test_metrics_are_not_served_through_the_proxy():
    """/metrics is for a Prometheus server on compose's network, which scrapes each copy (through the proxy it would
    get a random copy each time). Anyone who can reach the proxy gets 404."""
    assert re.search(r"location = /metrics \{\s*return 404;\s*\}", PROXY_CONF)


def test_the_api_embeds_questions_with_an_ollama_in_compose_once_it_has_the_index_s_model():
    """Not the Ollama app on the host: compose starts it, and the API waits until it is healthy, which it is only
    once it holds the embedding model, under the ID the index was built with (another build of the model would give
    vectors the index does not match, and search would quietly get worse)."""
    assert SERVICES["api"]["environment"]["OLLAMA_HOST"] == "http://embedder:11434"  # the copies' balancer
    assert SERVICES["api"]["depends_on"]["ollama"]["condition"] == "service_healthy"  # every copy has the model
    assert SERVICES["api"]["depends_on"]["embedder"]["condition"] == "service_healthy"
    assert "ports" not in SERVICES["ollama"] and "ports" not in SERVICES["embedder"]  # the host's Ollama keeps 11434
    check = SERVICES["ollama"]["healthcheck"]["test"][-1]
    assert f"^{config.EMBED_MODEL} " in check and re.search(r" \*[0-9a-f]{12}'$", check)


EMBEDDER_CONF = (ROOT / "infra" / "embedder" / "nginx.conf").read_text(encoding="utf-8")


def default(value: str) -> int:
    """The default of a compose variable, "${NAME:-4}" -> 4."""
    return int(re.fullmatch(r"\$\{\w+:-(\d+)\}", value)[1])


def test_questions_are_embedded_by_several_ollama_copies_each_given_to_the_least_busy():
    """Ollama embeds one request at a time per copy, so more at once needs more copies. Each request goes to the copy
    with the fewest open (a copy busy with one is not given a second while another is free), and the copies are
    looked up again by name, so scaling them needs no restart of the balancer."""
    assert default(SERVICES["ollama"]["deploy"]["replicas"]) >= 2  # one can restart while the other embeds
    upstream = re.search(r"upstream ollama \{(.*?)\}", EMBEDDER_CONF, re.S)[1]
    directives = [line.split("#")[0].strip() for line in upstream.splitlines()]
    assert "least_conn;" in directives and "server ollama:11434 resolve;" in directives
    assert any(line.startswith("zone ") for line in directives)  # `resolve` needs the list in shared memory
    assert "resolver 127.0.0.11" in EMBEDDER_CONF  # Docker's DNS on compose's network
    assert SERVICES["embedder"]["volumes"] == ["./infra/embedder/nginx.conf:/etc/nginx/nginx.conf:ro"]


def test_the_ollama_copies_together_use_no_more_cpu_threads_than_one_did():
    """Each copy gets EMBED_THREADS threads (the api sends them with every request: Ollama has no server setting for
    it). By default the copies together have the 8 threads one Ollama took on this computer's 8 cores: more threads
    than cores made them wait for each other (4 copies x 8 threads: 0.6 questions a second instead of 16)."""
    threads = SERVICES["api"]["environment"]["EMBED_THREADS"]
    assert default(SERVICES["ollama"]["deploy"]["replicas"]) * default(threads) == 8


def test_the_embedder_runs_as_nginx_s_own_user_with_no_rights_back():
    embedder = SERVICES["embedder"]
    assert embedder["user"] == "101:101" and "cap_add" not in embedder
    assert "pid /tmp/nginx.pid;" in EMBEDDER_CONF
    assert re.search(r"^\s*listen (\d+);", EMBEDDER_CONF, re.M)[1] == "11434"  # above 1024: no right needed
    temp_paths = re.findall(r"^\s*\w+_temp_path (\S+);", EMBEDDER_CONF, re.M)
    assert len(temp_paths) == 5 and all(path.startswith("/tmp/") for path in temp_paths)  # the only writable place


class Replaced(list):
    """A list Compose puts in place of the base file's (tagged !override or !reset), instead of adding to it."""


class ComposeLoader(yaml.SafeLoader):
    """YAML with Compose's merge tags, which yaml.safe_load refuses."""


class ReplacedMap(dict):
    """A mapping Compose puts in place of the base file's (tagged !override), instead of merging it."""


def _replaced(loader, tag, node):
    if isinstance(node, yaml.MappingNode):
        return ReplacedMap(loader.construct_mapping(node, deep=True))
    return Replaced(loader.construct_sequence(node, deep=True))


ComposeLoader.add_multi_constructor("!", _replaced)

# What Langfuse's own docker-compose.yml publishes, for the release infra/langfuse/setup.py pins (v4.88.0): read from
# the containers it made. Its file is downloaded, not in git, so its ports are written here.
LANGFUSE_PUBLISHES = {
    "langfuse-web": ["3000:3000"], "langfuse-worker": ["127.0.0.1:3030:3030"], "postgres": ["127.0.0.1:5432:5432"],
    "clickhouse": ["127.0.0.1:8123:8123", "127.0.0.1:9000:9000"], "redis": ["127.0.0.1:6379:6379"],
    "minio": ["9090:9000", "127.0.0.1:9091:9001"],
}


def host_ports(services: dict) -> list[int]:
    """The ports of this computer that the services publish ("[address:]host:container")."""
    return [int(str(port).rsplit(":", 2)[-2]) for service in services.values() for port in service.get("ports", [])]


def test_tracing_s_langfuse_and_the_study_assistant_can_run_at_the_same_time():
    """Both stacks run on this PC (tracing: infra/README.md), so no port of this computer may be published twice:
    the stack started second would fail to start the container that wants it (9090 was Prometheus's and MinIO's,
    6379 both Redises')."""
    folder = ROOT / "infra" / "langfuse"
    release = re.search(r'^RELEASE = "(.+)"', (folder / "setup.py").read_text(encoding="utf-8"), re.MULTILINE)[1]
    assert release == "v4.88.0"  # another release may publish other ports: read them again and update the list
    override = yaml.load((folder / "docker-compose.override.yml").read_text(encoding="utf-8"), Loader=ComposeLoader)
    langfuse = {}
    for name, ports in LANGFUSE_PUBLISHES.items():
        ours = override["services"].get(name, {}).get("ports", [])
        langfuse[name] = {"ports": ours if isinstance(ours, Replaced) else ports + ours}  # untagged: Compose adds
    ports = host_ports(SERVICES) + host_ports(langfuse)
    assert len(ports) == len(set(ports)), sorted(p for p in ports if ports.count(p) > 1)


def test_redis_s_password_is_not_on_its_command_line():
    """`ps` on the Docker host shows every container's command line to every user; the environment it does not."""
    assert "${REDIS_PASSWORD" not in " ".join(SERVICES["redis"]["command"])
    assert "requirepass" in SERVICES["redis"]["command"][-1]


def test_every_container_is_locked_down_and_every_image_pinned_by_digest():
    """Read-only files, no root rights, none to gain: compose's x-hardened block, merged into every service."""
    for name, service in SERVICES.items():
        assert service["read_only"] is True and service["cap_drop"] == ["ALL"], name
        assert service["security_opt"] == ["no-new-privileges:true"], name
        assert "build" in service or re.search(r"@sha256:[0-9a-f]{64}$", service["image"]), name
    assert set(SERVICES["proxy"]["cap_add"]) == {"CHOWN", "SETGID", "SETUID"}  # the only one with any right back
    assert all("cap_add" not in s for name, s in SERVICES.items() if name != "proxy")
    for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        if line.startswith("FROM ") or line.startswith("COPY --from="):
            assert re.search(r"@sha256:[0-9a-f]{64}", line), line


def test_stopping_an_api_copy_lets_its_answers_finish():
    longest = config.ANSWER_DEADLINE_SECONDS + config.QUESTION_EMBED_TIMEOUT
    grace = SERVICES["api"]["stop_grace_period"]
    assert grace.endswith("m") and int(grace[:-1]) * 60 > longest


def test_every_container_has_a_memory_limit_and_redis_s_is_above_its_own_cap():
    """A container past its limit is stopped and restarted, instead of the computer running out of memory for all."""
    limits = {name: s["deploy"]["resources"]["limits"]["memory"] for name, s in SERVICES.items()}
    assert all(re.fullmatch(r"\d+[mg]", limit) for limit in limits.values()), limits
    command = SERVICES["redis"]["command"][-1]
    cap_mb = int(re.search(r"--maxmemory (\d+)mb", command)[1])
    assert int(limits["redis"].rstrip("m")) > cap_mb  # room for Redis' own memory and the append-only file's rewrite


def test_python_in_the_api_image_is_the_app_s_own():
    """The README makes invite codes with `docker compose exec api python -m ragapp.invites`: `python` must be the
    app's environment (/app/.venv), not the base image's Python, which has none of its packages."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r'^ENV PATH="/app/\.venv/bin:\$PATH"$', dockerfile, re.M)
    assert "docker compose exec api python -m ragapp.invites" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_proxy_closes_an_idle_connection_to_a_copy_before_the_copy_does():
    """nginx reuses idle connections to the API copies (`keepalive`). If uvicorn closes one first, a request nginx sends
    on it at that moment fails with 502 (seen once in the load test, loadtest/students.py): the side that reuses a
    connection must give up on it first."""
    import uvicorn

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "--timeout-keep-alive" not in dockerfile  # so the API copies use uvicorn's default
    api_seconds = uvicorn.Config("ragapp.api:app").timeout_keep_alive
    proxy_seconds = int(setting("keepalive_timeout").removesuffix("s"))  # set: nginx's default (60 s) is longer
    assert proxy_seconds < api_seconds


# ---------------------------------------------------------------- rate limits at the proxy (nginx.conf)


def locations() -> dict[str, str]:
    """Each `location` block of the proxy: its match ("= /metrics", "/ask", "@too_many") -> its body."""
    blocks = re.findall(r"location\s+([^{]+)\{(.*?)\n\s*\}", PROXY_CONF, re.S)  # ends at a "}" on its own line
    return {match.strip(): body for match, body in blocks}


def zones() -> dict[str, dict]:
    """limit_req_zone name -> {"key", "rate": requests per second}."""
    found = {}
    for key, name, rate, unit in re.findall(r"limit_req_zone\s+(\S+)\s+zone=(\w+):\w+\s+rate=(\d+)r/([sm]);",
                                            PROXY_CONF):
        found[name] = {"key": key, "rate": int(rate) / (60 if unit == "m" else 1)}
    return found


def test_every_route_to_the_api_has_a_request_rate_limit_per_address():
    """A flood from one address is cut at the proxy, before it costs the API copies anything (reading and checking a
    body of up to 256 KiB comes before the 401). /invite-code, /ask*, /health and the rest each have their own."""
    proxied = {match: body for match, body in locations().items() if "proxy_pass" in body}
    assert {"= /invite-code", "/ask", "/health", "/"} <= set(proxied)
    for match, body in proxied.items():
        zone = re.search(r"limit_req zone=(\w+) burst=\d+ nodelay;", body)
        assert zone and zone[1] in zones(), match  # nodelay: within the burst nothing waits; past it, refused at once
        assert zones()[zone[1]]["key"] == "$binary_remote_addr", match
    assert re.search(r"limit_conn_zone \$binary_remote_addr zone=(\w+):\w+;", PROXY_CONF)
    assert re.search(r"^\s*limit_conn \w+ \d+;", PROXY_CONF, re.M)


def test_a_refusal_at_the_proxy_is_a_429_the_pages_can_read():
    """nginx refuses with 503 by default: 429 says it is about this client's address, not the service. The body is
    JSON with a "detail", as the API's own refusals, and Retry-After says when to try again."""
    assert setting("limit_req_status") == "429" and setting("limit_conn_status") == "429"
    assert setting("error_page") == "429 = @too_many"
    refusal = locations()["@too_many"]
    assert "default_type application/json;" in refusal and re.search(r"add_header Retry-After \d+ always;", refusal)
    body = re.search(r"return 429 '(.+)';", refusal)[1]
    assert set(json.loads(body)) == {"detail"}


def test_the_limits_are_sized_for_a_campus_behind_one_address_not_for_one_student():
    """Every student on the campus network can share one address (NAT): a per-address limit at one student's size
    would refuse a whole lecture hall. Questions: room for at least 30 students each asking as fast as the API allows."""
    ask = zones()[re.search(r"limit_req zone=(\w+)", locations()["/ask"])[1]]
    assert ask["rate"] * 60 >= 30 * config.USER_QUESTIONS_PER_MINUTE


def test_every_container_s_logs_have_a_size_limit():
    """Docker's default json-file driver keeps every log line forever, until the disk is full: each service keeps at
    most max-file files of max-size each, and Docker deletes the oldest."""
    for name, service in SERVICES.items():
        logging = service["logging"]
        assert logging["driver"] == "json-file", name
        assert re.fullmatch(r"\d+m", logging["options"]["max-size"]), name
        assert int(logging["options"]["max-file"]) >= 2, name  # one file being written, at least one before it


# ---------------------------------------------------------------- monitoring: Prometheus and its alert rules


PROMETHEUS = ROOT / "infra" / "prometheus"


def test_prometheus_scrapes_every_api_copy_on_compose_s_network():
    """By Docker's DNS name, so each copy is scraped on its own and a new or restarted copy is found by itself."""
    config_ = yaml.safe_load((PROMETHEUS / "prometheus.yml").read_text(encoding="utf-8"))
    (job,) = [job for job in config_["scrape_configs"] if job["job_name"] == "api"]
    assert job["dns_sd_configs"] == [{"names": ["api"], "type": "A", "port": 8000, "refresh_interval": "15s"}]
    assert config_["rule_files"] == ["alerts.yml"]
    service = SERVICES["prometheus"]
    assert "./infra/prometheus:/etc/prometheus:ro" in service["volumes"]
    assert all(port.startswith("127.0.0.1:") for port in service["ports"])  # its UI has no login
    assert any("retention.size" in arg for arg in service["command"])  # its disk use has a cap


def alert_rules() -> list[dict]:
    rules = yaml.safe_load((PROMETHEUS / "alerts.yml").read_text(encoding="utf-8"))
    return [rule for group in rules["groups"] for rule in group["rules"]]


def test_every_alert_says_what_to_do_and_how_bad_it_is():
    names = {rule["alert"] for rule in alert_rules()}
    assert {"ApiCopyDown", "NoApiCopy", "RedisDown", "LlmServerDown", "ManyQuestionsRefused",
            "DailyBudgetNearlyUsed", "CalendarEndingSoon", "AnswersFailing"} <= names
    for rule in alert_rules():
        assert rule["labels"]["severity"] in {"critical", "warning"}, rule["alert"]
        assert rule["annotations"]["summary"] and rule["annotations"]["action"], rule["alert"]


def test_every_metric_an_alert_uses_is_one_the_api_exports():
    """A renamed metric would leave its alert silent forever (a rule on a series that never exists never fires)."""
    from prometheus_client.metrics import MetricWrapperBase

    from ragapp import metrics

    families = [f for m in vars(metrics).values() if isinstance(m, MetricWrapperBase) for f in m.describe()]
    exported = {f.name + ("_total" if f.type == "counter" else "") for f in families}  # without reading any value
    exported |= set(metrics.State.HELP)  # read at each scrape
    used = {name for rule in alert_rules() for name in re.findall(r"\bragapp_\w+", rule["expr"])}
    assert used and used <= exported, used - exported


def test_every_setting_an_alert_tells_you_to_change_is_one_the_app_reads():
    """An `action` naming a setting the app no longer reads sends the operator the wrong way, or worse: a setting that
    became derived stops the app at its start (config.py). The settings are the names config.py reads with
    os.getenv("NAME"); a name in capitals with an underscore in an action must be one of them."""
    config_py = (ROOT / "src" / "ragapp" / "config.py").read_text(encoding="utf-8")
    read = set(re.findall(r'os\.getenv\("([A-Z0-9_]+)"', config_py))
    named = {name for rule in alert_rules() for name in re.findall(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b",
                                                                    rule["annotations"]["action"])}
    assert named <= read, named - read


def test_the_alert_rules_have_a_test_for_each_alert():
    """alerts_test.yml (promtool test rules) checks each rule fires when it should; this checks none was left out."""
    tests = yaml.safe_load((PROMETHEUS / "alerts_test.yml").read_text(encoding="utf-8"))
    tested = {case["alertname"] for test in tests["tests"] for case in test["alert_rule_test"]}
    assert tested == {rule["alert"] for rule in alert_rules()}


ALERTMANAGER = yaml.safe_load((ROOT / "infra" / "alertmanager" / "alertmanager.yml").read_text(encoding="utf-8"))


def test_prometheus_sends_what_fires_to_alertmanager_which_mails_a_person():
    """Without it an alert shows only in Prometheus' UI, which nobody watches. Each receiver mails, also when the
    alert is over (Alertmanager's default for mail is not to), through an SMTP server that is a compose service."""
    config_ = yaml.safe_load((PROMETHEUS / "prometheus.yml").read_text(encoding="utf-8"))
    (manager,) = config_["alerting"]["alertmanagers"]
    assert manager["static_configs"] == [{"targets": ["alertmanager:9093"]}]
    assert "./infra/alertmanager:/etc/alertmanager:ro" in SERVICES["alertmanager"]["volumes"]
    for receiver in ALERTMANAGER["receivers"]:
        (mail,) = receiver["email_configs"]
        assert mail["to"] and mail["send_resolved"] is True, receiver["name"]
    assert ALERTMANAGER["global"]["smtp_smarthost"].split(":")[0] in SERVICES
    for name in ("alertmanager", "mailpit"):  # their pages have no login
        assert all(port.startswith("127.0.0.1:") for port in SERVICES[name]["ports"]), name
    for name in ("alertmanager", "prometheus"):  # a mail's links: to this computer's port, not a container's id
        host_port = SERVICES[name]["ports"][0].split(":")[1]
        assert f"--web.external-url=http://localhost:{host_port}" in SERVICES[name]["command"], name


def test_critical_alerts_are_mailed_at_once_and_warnings_bundled():
    """The route by severity: every severity a rule gives has its receiver, and a critical alert (students get no
    answers now) waits seconds, not the minute warnings wait to be bundled into one mail."""
    route = ALERTMANAGER["route"]
    by_severity = {r["matchers"][0].split("=")[1].strip('"'): r for r in route["routes"]}
    assert set(by_severity) == {"critical"}  # warnings: the default route
    receivers = {r["name"] for r in ALERTMANAGER["receivers"]}
    assert route["receiver"] in receivers and by_severity["critical"]["receiver"] in receivers
    assert by_severity["critical"]["receiver"] != route["receiver"]
    assert {rule["labels"]["severity"] for rule in alert_rules()} == {"critical", "warning"}

    def seconds(duration: str) -> int:
        return int(duration[:-1]) * {"s": 1, "m": 60, "h": 3600}[duration[-1]]

    assert seconds(by_severity["critical"]["group_wait"]) <= 30 < seconds(route["group_wait"])
    assert seconds(by_severity["critical"]["repeat_interval"]) < seconds(route["repeat_interval"])


def test_a_container_that_is_not_root_can_still_write_its_tmpfs_after_a_restart():
    """Docker mounts a tmpfs world-writable at a container's first start but root-only (0755) at a restart: without
    mode=1777, Redis (user redis) could not write its config after a crash and would restart forever."""
    for name in ("redis", "api", "embedder"):
        for mount in SERVICES[name]["tmpfs"]:
            assert mount.endswith(":mode=1777"), (name, mount)


# ---------------------------------------------------------------- backups (infra/backup, src/ragapp/backup.py)


def test_redis_is_backed_up_with_redis_s_own_tool_into_a_volume_of_its_own():
    """`redis-cli --rdb`: a snapshot of one moment, while Redis keeps answering. Same pinned image as Redis itself."""
    service = SERVICES["redis-backup"]
    assert service["image"] == SERVICES["redis"]["image"]
    assert "./infra/backup/redis-backup.sh:/backup.sh:ro" in service["volumes"]
    assert "redis_backups:/data" in service["volumes"]  # not redis_data: a lost data volume must not take the backups
    assert "redis-cli -h redis --rdb" in (ROOT / "infra" / "backup" / "redis-backup.sh").read_text(encoding="utf-8")


def test_both_backup_jobs_try_a_failure_again_soon_with_the_same_waits():
    """After a restart of the computer every container starts at once: Redis or Qdrant may not answer the first try.
    Both jobs try again after 5 minutes, doubling, at most their interval (backup.py's test checks the sequence;
    the shell's was checked in the Redis image's sh), not a whole day later."""
    from ragapp import backup

    script = (ROOT / "infra" / "backup" / "redis-backup.sh").read_text(encoding="utf-8")
    assert f"retry={backup.RETRY_FIRST_SECONDS}" in script and "retry=$((retry * 2))" in script
    assert 'sleep "$wait"' in script and 'sleep "$((BACKUP_EVERY_HOURS * 3600))"' not in script


def test_qdrant_snapshots_are_listed_from_a_read_only_mount():
    """qdrant-backup only asks Qdrant for snapshots; it can read the folder's names (also of deleted collections)
    but change nothing there."""
    service = SERVICES["qdrant-backup"]
    assert "qdrant_snapshots:/qdrant/snapshots:ro" in service["volumes"]
    assert "qdrant_snapshots:/qdrant/snapshots" in SERVICES["qdrant"]["volumes"]  # the same folder, the same path
    assert service["command"][:3] == ["python", "-m", "ragapp.backup"]


OFFSITE_SH = (ROOT / "infra" / "backup" / "offsite.sh").read_text(encoding="utf-8")


def test_every_backup_is_copied_to_object_storage_from_the_volumes_the_backups_are_written_to():
    """offsite-backup reads the two backup volumes (read-only) and copies them to an S3 bucket: by default the MinIO
    stand-in in compose, which publishes no port; OFFSITE_S3_ENDPOINT points it elsewhere."""
    service = SERVICES["offsite-backup"]
    assert "redis_backups:/backups/redis:ro" in service["volumes"]
    assert "qdrant_snapshots:/backups/qdrant:ro" in service["volumes"]
    assert "redis_backups:/data" in SERVICES["redis-backup"]["volumes"]  # where they are written
    # redis-backup mounts a new redis_backups first, so it is the user redis's (whoever mounts first sets the owner)
    assert service["depends_on"]["redis-backup"] == {"condition": "service_started"}
    env = service["environment"]
    assert env["RCLONE_CONFIG_OFFSITE_TYPE"] == "s3"
    assert env["RCLONE_CONFIG_OFFSITE_ENDPOINT"] == "${OFFSITE_S3_ENDPOINT:-http://offsite:9000}"
    assert "ports" not in SERVICES["offsite"]
    assert env["RCLONE_CONFIG_OFFSITE_SECRET_ACCESS_KEY"].startswith("${OFFSITE_SECRET_KEY:?")  # no default secret
    assert SERVICES["offsite"]["environment"]["MINIO_ROOT_PASSWORD"].startswith("${OFFSITE_SECRET_KEY:?")


def test_a_backup_deleted_here_keeps_its_offsite_copy():
    """`rclone copy` only adds; `sync` (or a --delete flag) would delete in the bucket what is gone here, so a lost
    volume would take its copies with it at the next round."""
    commands = re.findall(r"\brclone (\w+)", OFFSITE_SH)
    assert "copy" in commands and "sync" not in commands and "--delete" not in OFFSITE_SH
    assert "deletefile" in commands  # only the bucket's own retention deletes there


def test_the_offsite_copies_are_kept_longer_than_the_local_ones():
    """Each kind has its own count in the bucket (a snapshot is the whole index, a Redis backup a few KB), more than
    the local ones keep: the copies outlast the backups here."""
    from ragapp import backup

    env = SERVICES["offsite-backup"]["environment"]
    assert env["OFFSITE_KEEP_REDIS"] > SERVICES["redis-backup"]["environment"]["BACKUP_KEEP"]
    assert env["OFFSITE_KEEP_QDRANT"] > backup.KEEP
    assert "copy_and_trim redis 'redis-*.rdb' \"$OFFSITE_KEEP_REDIS\"" in OFFSITE_SH
    assert "copy_and_trim qdrant '*/*.snapshot' \"$OFFSITE_KEEP_QDRANT\"" in OFFSITE_SH


def test_the_bucket_never_deletes_the_copy_of_a_backup_still_here():
    """Else a backup older than the bucket's newest KEEP but still here (a snapshot kept with an older index version)
    would be deleted there and uploaded again at every round. The check is in the trim loop, before deletefile."""
    trim = OFFSITE_SH[OFFSITE_SH.index("copy_and_trim() {"):OFFSITE_SH.index("\n}\n", OFFSITE_SH.index("copy_and_trim"))]
    assert trim.index('[ -e "/backups/$1/$old" ] && continue') < trim.index("rclone deletefile")


BACKUP_JOBS = {"redis-backup": ROOT / "infra" / "backup" / "redis-backup.sh",
               "qdrant-backup": ROOT / "src" / "ragapp" / "backup.py",
               "offsite-backup": ROOT / "infra" / "backup" / "offsite.sh"}


def test_every_backup_job_reports_to_the_pushgateway_that_prometheus_reads():
    """The backup jobs are loops with no server of their own: each sends its state to the Pushgateway, and
    Prometheus reads it there keeping each job's name (honor_labels), which the BackupMissing alert names."""
    for name in BACKUP_JOBS:
        assert SERVICES[name]["environment"]["PUSHGATEWAY_URL"] == "http://pushgateway:9091", name
    config_ = yaml.safe_load((PROMETHEUS / "prometheus.yml").read_text(encoding="utf-8"))
    (job,) = [job for job in config_["scrape_configs"] if job["job_name"] == "backups"]
    assert job["honor_labels"] is True and job["static_configs"] == [{"targets": ["pushgateway:9091"]}]
    assert "pushgateway_data:/pushgateway" in SERVICES["pushgateway"]["volumes"]  # a restart forgets no job
    assert "ports" not in SERVICES["pushgateway"]


def test_every_metric_a_backup_alert_uses_is_one_every_backup_job_reports():
    """As for the API's metrics: a renamed metric would leave the alert silent forever, for that job."""
    used = {name for rule in alert_rules() for name in re.findall(r"\bbackup_\w+", rule["expr"])}
    assert used == {"backup_every_seconds", "backup_last_success_timestamp_seconds",
                    "backup_started_timestamp_seconds"}
    for job, source in BACKUP_JOBS.items():
        code = source.read_text(encoding="utf-8")
        assert all(name in code for name in used), (job, {name for name in used if name not in code})
        assert job in code  # the name it reports under, which the alert's action uses with docker compose


def test_a_starting_api_copy_is_checked_every_few_seconds():
    """A deploy (infra/ops.py) waits for each new copy to be healthy: at the 30 s interval that would take 30 s a copy."""
    check = SERVICES["api"]["healthcheck"]
    assert check["start_interval"] == "2s" and check["interval"] == "30s"


# ---------------------------------------------------------------- on a server: docker-compose.prod.yml, ACME


PROD = yaml.load((ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8"), Loader=ComposeLoader)
ACME = ROOT / "infra" / "proxy" / "acme"
TEMPLATES = {path.relative_to(ACME).as_posix(): path.read_text(encoding="utf-8") for path in ACME.rglob("*.template")}
ACMETEST = yaml.load((ROOT / "infra" / "acmetest" / "compose.yml").read_text(encoding="utf-8"), Loader=ComposeLoader)


def test_on_a_server_the_proxy_takes_443_and_80_and_publishes_no_8000():
    """Tagged !override, so Compose replaces the base file's ports (127.0.0.1:8000 and :8443) instead of adding to them.
    80 goes to the server that only redirects to https and answers the ACME check (8080, nginx.conf)."""
    ports = PROD["services"]["proxy"]["ports"]
    assert isinstance(ports, Replaced) and set(ports) == {"443:8443", "80:8080"}
    assert [name for name, service in PROD["services"].items() if "ports" in service] == ["proxy"]
    assert "listen 8080;" in PROXY_CONF and "return 308 https://$host$request_uri;" in PROXY_CONF


def test_the_domain_and_the_acme_server_come_from_the_environment():
    """The nginx image fills ${NAME} into each template at start (envsubst), for the names that match
    NGINX_ENVSUBST_FILTER only: nginx's own lower-case $variables stay as they are."""
    proxy = PROD["services"]["proxy"]
    env = proxy["environment"]
    assert env["ACME_DOMAIN"].startswith("${ACME_DOMAIN:?")  # no default: compose refuses to start without it
    assert env["ACME_DIRECTORY"] == "${ACME_DIRECTORY:-https://acme-v02.api.letsencrypt.org/directory}"
    assert env["NGINX_ENVSUBST_FILTER"] == "^ACME_"
    filled = {name for text in TEMPLATES.values() for name in re.findall(r"\$\{(\w+)\}", text)}
    assert filled == {"ACME_DOMAIN", "ACME_DIRECTORY", "ACME_CA_FILE"} and filled <= set(env)
    nginx_variables = {name for text in TEMPLATES.values() for name in re.findall(r"\$([a-z_]+)", text)}
    assert nginx_variables and not any(re.search(env["NGINX_ENVSUBST_FILTER"], name) for name in nginx_variables)
    # the filled-in files go to a writable folder in memory, where nginx.conf includes them
    assert "./infra/proxy/acme:/etc/nginx/templates:ro" in proxy["volumes"]
    assert env["NGINX_ENVSUBST_OUTPUT_DIR"] == "/etc/nginx/tls" and "/etc/nginx/tls" in proxy["tmpfs"]
    assert set(TEMPLATES) == {"server.conf.template", "http/issuer.conf.template"}
    assert "include /etc/nginx/tls/http/*.conf;" in PROXY_CONF  # a wildcard: matches nothing on this computer
    assert "server_name ${ACME_DOMAIN};" in TEMPLATES["server.conf.template"]


def test_on_a_server_nginx_starts_without_certificate_files():
    """No certs folder is mounted: the certificate is nginx's ACME module's, from memory ($acme_certificate, read at each
    handshake). Until the first one is there, https handshakes fail and port 80 still answers (infra/acmetest)."""
    proxy = PROD["services"]["proxy"]
    assert isinstance(proxy["volumes"], Replaced)  # the base file's certs mount and tls-files.conf are not added
    assert not any("certs" in volume or "tls-files" in volume for volume in proxy["volumes"])
    server = TEMPLATES["server.conf.template"]
    assert "ssl_certificate     $acme_certificate;" in server and "ssl_certificate_key $acme_certificate_key;" in server
    assert "/etc/nginx/certs" not in "".join(TEMPLATES.values())


def test_on_a_server_nginx_renews_the_certificate_and_keeps_it_across_restarts():
    """The module renews by itself (when the ACME server suggests, or after 2/3 of the certificate's life). It keeps the
    account and the certificate in state_path, a volume: a restart reuses them instead of asking again (Let's Encrypt
    allows 5 certificates for the same names a week). nginx's main process reads them back at start; the workers wrote
    them readable by their user only, so it needs the right to read any file (seen in infra/acmetest without it: a new
    certificate at every restart)."""
    assert setting("load_module") == "modules/ngx_http_acme_module.so"
    issuer = TEMPLATES["http/issuer.conf.template"]
    name = re.search(r"acme_issuer (\w+) \{", issuer)[1]
    assert re.search(rf"^acme_certificate {name};", TEMPLATES["server.conf.template"], re.M)
    assert "uri ${ACME_DIRECTORY};" in issuer and "accept_terms_of_service;" in issuer
    state = re.search(r"state_path (\S+);", issuer)[1]
    volume = next(v.split(":") for v in PROD["services"]["proxy"]["volumes"] if v.split(":")[1] == state)
    assert volume[0] in PROD["volumes"]  # a named volume, not the container's own files
    assert PROD["services"]["proxy"]["cap_add"] == ["DAC_READ_SEARCH"]  # added to the base file's three (read only)


def test_on_a_server_the_proxy_stays_locked_down():
    """The override changes only ports, files and environment: the base file's x-hardened, logging, memory limit and
    digest-pinned image stay (Compose merges the override into them)."""
    proxy = PROD["services"]["proxy"]
    assert set(proxy) == {"ports", "environment", "volumes", "tmpfs", "cap_add"}
    assert set(PROD["services"]) == {"proxy"}


def test_the_acme_test_checks_the_challenge_where_let_s_encrypt_would():
    """Pebble (Let's Encrypt's ACME test server) checks http-01 on 8080, the container port docker-compose.prod.yml
    publishes as 80, and finds the proxy by the domain's name (a network alias standing in for DNS)."""
    pebble = json.loads((ROOT / "infra" / "acmetest" / "pebble-config.json").read_text(encoding="utf-8"))["pebble"]
    assert f"80:{pebble['httpPort']}" in PROD["services"]["proxy"]["ports"]
    proxy = ACMETEST["services"]["proxy"]
    assert proxy["networks"]["default"]["aliases"] == ["rag.test"]
    assert ACMETEST["services"]["api"]["environment"]["FORWARDED_ALLOW_IPS"] == proxy["networks"]["default"]["ipv4_address"]


def test_the_acme_test_runs_next_to_the_stack_and_is_locked_down_too():
    """Another project name, subnet and host ports than docker-compose.yml (and none of 80/443, often taken)."""
    assert ACMETEST["name"] != COMPOSE.get("name", "rag")
    ours = ipaddress.ip_network(COMPOSE["networks"]["default"]["ipam"]["config"][0]["subnet"])
    theirs = ipaddress.ip_network(ACMETEST["networks"]["default"]["ipam"]["config"][0]["subnet"])
    assert not ours.overlaps(theirs)
    test_ports = host_ports(ACMETEST["services"])
    assert not set(test_ports) & set(host_ports(SERVICES)) and not {80, 443} & set(test_ports)
    pebble = ACMETEST["services"]["pebble"]
    assert pebble["read_only"] is True and pebble["cap_drop"] == ["ALL"]
    assert pebble["security_opt"] == ["no-new-privileges:true"] and pebble["logging"]["driver"] == "json-file"
    assert re.search(r"@sha256:[0-9a-f]{64}$", pebble["image"]) and pebble["deploy"]["resources"]["limits"]["memory"]
    assert ACMETEST["services"]["api"]["env_file"] == []  # never the project's .env (the real LLM key)
