"""Load test 2 (loadtest/scaling.py): what it reads from each copy's /metrics and from docker stats, and the
students' changes it needs (several copies, no repeated question)."""

import itertools
import re
from pathlib import Path

import pytest
import yaml

from scaling import add_samples, done_answers, env_value, mean_steps, service
from students import numbered

ROOT = Path(__file__).resolve().parents[1]


def metrics_text(rewrite: tuple[float, int], retrieve: tuple[float, int], done: int) -> str:
    """A copy's /metrics, as prometheus_client writes it (only the lines the load test reads, among others)."""
    return "\n".join([
        "# HELP ragapp_answers_total Answers, by how they ended",
        f'ragapp_answers_total{{outcome="done",streamed="true"}} {float(done)}',
        'ragapp_answers_total{outcome="failed",streamed="true"} 3.0',
        f'ragapp_answer_seconds_count{{step="rewrite"}} {float(rewrite[1])}',
        f'ragapp_answer_seconds_sum{{step="rewrite"}} {rewrite[0]}',
        'ragapp_answer_seconds_bucket{le="1.0",step="rewrite"} 1.0',
        f'ragapp_answer_seconds_count{{step="retrieve"}} {float(retrieve[1])}',
        f'ragapp_answer_seconds_sum{{step="retrieve"}} {retrieve[0]}',
    ]) + "\n"


def test_the_mean_of_each_step_counts_only_the_answers_of_this_level_on_every_copy():
    before = [metrics_text((10.0, 10), (5.0, 10), 10), metrics_text((0.0, 0), (0.0, 0), 0)]
    after = [metrics_text((13.0, 13), (8.0, 13), 13), metrics_text((1.0, 1), (3.0, 1), 1)]
    # rewrite: (3 + 1) s over 4 answers; retrieve: (3 + 3) s over 4
    assert mean_steps(before, after) == {"retrieve": 1.5, "rewrite": 1.0}
    assert [done_answers(new) - done_answers(old) for old, new in zip(before, after)] == [3, 1]


def test_a_copy_without_answers_yet_has_no_step_lines():
    assert mean_steps([""], [""]) == {}
    assert done_answers("") == 0


def test_cpu_samples_are_kept_per_service_and_per_api_copy():
    samples = {}
    add_samples(samples, "ragapp-loadtest-api-1 150.5%\nragapp-loadtest-api-2 90.0%\n"
                         "ragapp-loadtest-ollama-1 20.0%\nragapp-loadtest-fake-llm-1 5%\n"
                         "rag-api-1 99.0%\nopstest-qdrant-1 1.0%\n")  # other projects' containers are left out
    add_samples(samples, "ragapp-loadtest-ollama-1 40.0%\nragapp-loadtest-qdrant-1 --\n")  # starting: no value
    assert samples == {"api-1": [150.5], "api-2": [90.0], "ollama-1": [20.0, 40.0], "fake-llm": [5.0]}
    assert service("ragapp-loadtest-redis-1") == "redis"


def test_unique_questions_never_repeat_so_no_expansion_comes_from_the_cache():
    asked = list(itertools.islice(numbered(["a", "b"]), 5))
    assert [question[0] for question in asked] == ["a", "b", "a", "b", "a"]
    assert len(set(asked)) == len(asked)
    again = list(itertools.islice(numbered(["a", "b"]), 5))  # a second run: none of the first run's questions
    assert not set(asked) & set(again)


def _load_override() -> dict:
    """loadtest/compose.yml, with compose's own !override / !reset tags read as plain values."""
    class Loader(yaml.SafeLoader):
        pass

    def plain(loader, node):
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        return loader.construct_scalar(node)

    Loader.add_constructor("!override", plain)
    Loader.add_constructor("!reset", plain)
    return yaml.load((ROOT / "loadtest" / "compose.yml").read_text(encoding="utf-8"), Loader=Loader)


def _host_ports(services: dict) -> set[str]:
    return {port.rsplit(":", 1)[0] for s in services.values() for port in s.get("ports", [])}


def test_the_load_test_stack_asks_only_the_fake_and_never_reads_the_real_env_file():
    api = _load_override()["services"]["api"]
    assert api["env_file"] == []  # the project's .env holds the real BUas address and key
    assert api["environment"]["BUAS_LLM_BASE_URL"] == "http://fake-llm:8099/v1"


def test_the_load_test_stack_can_run_next_to_the_real_one():
    """Its own project name, host ports and subnet: starting it changes nothing of a running stack."""
    base = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    test = _load_override()
    assert test["name"] != "rag"
    assert not _host_ports(test["services"]) & _host_ports(base["services"])
    base_net = base["networks"]["default"]["ipam"]["config"][0]["subnet"]
    assert defaults(test["networks"]["default"]["ipam"]["config"][0]["subnet"]) != base_net


def defaults(value: str) -> str:
    """A compose value with each ${NAME:-default} replaced by its default."""
    return re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", value)


def test_the_load_test_s_subnet_and_trusted_proxy_address_move_together():
    """LOADTEST_NET moves the whole test to another subnet (next to another load test): the address the API trusts
    forwarded headers from must be the proxy's in that subnet."""
    test = _load_override()
    subnet = test["networks"]["default"]["ipam"]["config"][0]["subnet"]
    proxy = test["services"]["proxy"]["networks"]["default"]["ipv4_address"]
    assert test["services"]["api"]["environment"]["FORWARDED_ALLOW_IPS"] == proxy
    assert subnet.startswith("${LOADTEST_NET:-") and proxy.startswith("${LOADTEST_NET:-")
    assert defaults(proxy) == defaults(subnet).removesuffix("0/24") + "10"


def test_the_load_test_reads_the_embedding_settings_from_its_env_file(tmp_path):
    env = tmp_path / "lt.env"
    env.write_text("REDIS_PASSWORD=x\nEMBEDDERS = 4\n", encoding="utf-8")
    assert env_value(env, "EMBEDDERS", "2") == "4"
    assert env_value(env, "EMBED_THREADS", "4") == "4"  # not in the file: compose's default
    api = _load_override()["services"]["api"]["environment"]
    assert defaults(api["EMBED_QUESTIONS_PER_MINUTE"]).isdigit()


def test_the_embedding_benchmark_sends_what_an_answer_sends_and_finds_any_changed_number():
    """loadtest/embed_bench.py: one request per question with its search queries (the question and the fake's
    expansion), the thread option only when given; a setup's vectors must match the reference's exactly."""
    from embed_bench import EXPANSION, body, largest_difference

    from ragapp import config

    assert body("q", {}) == {"model": config.EMBED_MODEL, "input": ["q", EXPANSION]}
    assert body("q", {"num_thread": 2})["options"] == {"num_thread": 2}
    same = [[[0.1, 0.2], [0.3, 0.4]]]
    assert largest_difference(same, same) == 0.0
    assert largest_difference(same, [[[0.1, 0.2], [0.3, 0.5]]]) == pytest.approx(0.1)
