"""docker-compose.yml runs two copies of the API behind one proxy (a config check; README "Running it" shows them
running). Both copies share Redis and Qdrant, so the proxy may send any request to either."""

import re
from pathlib import Path

import yaml

from ragapp import config

ROOT = Path(__file__).resolve().parents[1]
SERVICES = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
PROXY_CONF = (ROOT / "infra" / "proxy" / "nginx.conf").read_text(encoding="utf-8")


def setting(name: str) -> str:
    """The value of the nginx directive `name` (comments left out)."""
    lines = [line.split("#")[0].strip() for line in PROXY_CONF.splitlines()]
    return next(line.split(None, 1)[1].rstrip(";") for line in lines if line.split(None, 1)[:1] == [name])


def test_two_api_copies_are_reached_only_through_the_proxy():
    assert SERVICES["api"]["deploy"]["replicas"] == 2
    assert "ports" not in SERVICES["api"]  # two copies cannot both take port 8000, and none is reached directly
    assert SERVICES["proxy"]["ports"] == ["127.0.0.1:8000:8000"]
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
    """The API trusts X-Forwarded-For (FORWARDED_ALLOW_IPS) for the per-address question limit. The proxy must replace
    the header with the address it sees: appending ($proxy_add_x_forwarded_for) would keep what the client wrote."""
    assert SERVICES["api"]["environment"]["FORWARDED_ALLOW_IPS"] == "*"
    assert re.findall(r"proxy_set_header X-Forwarded-For (\S+);", PROXY_CONF) == ["$remote_addr"]


def test_answers_stream_through_the_proxy_and_are_not_cut_off():
    assert setting("proxy_buffering") == "off"  # each answer line as soon as it is written
    longest = config.ANSWER_DEADLINE_SECONDS + config.QUESTION_EMBED_TIMEOUT  # as the answer slot (shared_state.py)
    assert int(setting("proxy_read_timeout").rstrip("s")) > longest


def test_redis_has_a_memory_cap_and_refuses_writes_past_it_instead_of_dropping_keys():
    """Without a cap Redis grows until the machine runs out of memory. Past the cap it must refuse writes (the API
    answers 503), not evict keys: evicting a limit's window would hand out its questions again."""
    command = SERVICES["redis"]["command"]
    assert command[command.index("--maxmemory") + 1].endswith("mb")
    assert command[command.index("--maxmemory-policy") + 1] == "noeviction"


def test_metrics_are_not_served_through_the_proxy():
    """/metrics is for a Prometheus server on compose's network, which scrapes each copy (through the proxy it would
    get a random copy each time). Anyone who can reach the proxy gets 404."""
    assert re.search(r"location = /metrics \{\s*return 404;\s*\}", PROXY_CONF)


def test_the_api_embeds_questions_with_an_ollama_in_compose_once_it_has_the_index_s_model():
    """Not the Ollama app on the host: compose starts it, and the API waits until it is healthy, which it is only
    once it holds the embedding model, under the ID the index was built with (another build of the model would give
    vectors the index does not match, and search would quietly get worse)."""
    assert SERVICES["api"]["environment"]["OLLAMA_HOST"] == "http://ollama:11434"
    assert SERVICES["api"]["depends_on"]["ollama"]["condition"] == "service_healthy"
    assert "ports" not in SERVICES["ollama"]  # the host's own Ollama app keeps port 11434
    check = SERVICES["ollama"]["healthcheck"]["test"][-1]
    assert f"^{config.EMBED_MODEL} " in check and re.search(r" \*[0-9a-f]{12}'$", check)
