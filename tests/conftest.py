"""Shared test setup. Runs before any test module imports ragapp.

Tests never send traces: a developer's .env may say TRACING=1, and api.py installs the real OTLP exporter as
OpenTelemetry's one global tracer provider at import, which would hide the in-memory provider the tracing tests use.
An environment variable wins over .env (config.load_env_file never overrides one that is set).

Tests never query Qdrant for neighbour chunks (NEIGHBOURS=1 is the default): the lookup finds no neighbours, so a
pipeline test's passages are its own chunks. test_neighbours.py replaces it with a made-up page. Nor for the block
page the student line's week plan comes from: no page, so no plan (test_block_filter.py gives it a timeline).

The API needs REDIS_URL to start (shared_state.py). Tests give it an address that cannot resolve, and replace the
API's Redis state with fakeredis (api_redis below); a test that forgot to would fail to connect, never touch a real
Redis.

Every test starts with the LLM server counting as up (a fresh llm.breaker), and without the pause before a retry.

The Qdrant and Redis tests run on Qdrant's in-memory mode and an in-memory fake Redis, or on real servers when
TEST_QDRANT_URL / TEST_REDIS_URL are set (the qdrant and redis_server fixtures). CI's integration job runs them on
the Qdrant and Redis versions docker compose runs (.github/workflows/tests.yml). Locally, for example:
  docker run -d --rm -p 127.0.0.1:16333:6333 qdrant/qdrant:v1.20.2
  docker run -d --rm -p 127.0.0.1:16379:6379 redis:8.12.0-alpine
  TEST_QDRANT_URL=http://127.0.0.1:16333 TEST_REDIS_URL=redis://127.0.0.1:16379/0 uv run pytest tests/test_store.py ...
"""

import os

import pytest

os.environ["TRACING"] = "0"
os.environ["REDIS_URL"] = "redis://redis-is-faked-in-tests.invalid:6379/0"


@pytest.fixture(autouse=True)
def no_neighbour_lookup(monkeypatch):
    import ragapp.neighbours as neighbours

    monkeypatch.setattr(neighbours, "fetch_texts", lambda wanted: {})


@pytest.fixture(autouse=True)
def no_week_plan_lookup(monkeypatch):
    import ragapp.student as student

    monkeypatch.setattr(student, "page_text", lambda doc_id: "")


@pytest.fixture(autouse=True)
def fresh_llm_breaker(monkeypatch):
    import ragapp.llm as llm
    from ragapp import config

    monkeypatch.setattr(llm, "breaker", llm.Breaker(config.LLM_DOWN_AFTER_FAILURES, config.LLM_DOWN_SECONDS))
    monkeypatch.setattr(llm, "RETRY_PAUSE", 0)


TEST_PREFIX = "pytest_"  # on a real Qdrant, tests name every collection and alias with this, and delete only those


@pytest.fixture
def qdrant():
    """A Qdrant client: the in-memory mode, or with TEST_QDRANT_URL that server (TEST_QDRANT_API_KEY if it asks for
    one). On a server, every collection and alias named pytest_* is deleted before and after the test, and nothing
    else is touched."""
    from qdrant_client import QdrantClient

    url = os.getenv("TEST_QDRANT_URL")
    if not url:
        yield QdrantClient(":memory:")
        return
    client = QdrantClient(url=url, api_key=os.getenv("TEST_QDRANT_API_KEY") or None)
    _delete_test_collections(client)
    yield client
    _delete_test_collections(client)
    client.close()


def _delete_test_collections(client) -> None:
    from qdrant_client.models import DeleteAlias, DeleteAliasOperation

    aliases = [a.alias_name for a in client.get_aliases().aliases if a.alias_name.startswith(TEST_PREFIX)]
    if aliases:
        client.update_collection_aliases(change_aliases_operations=[
            DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)) for alias in aliases])
    for collection in client.get_collections().collections:
        if collection.name.startswith(TEST_PREFIX):
            client.delete_collection(collection.name)


@pytest.fixture
def redis_server():
    """connect(decode_responses=False) -> a new client of one Redis server, as each copy of the API has its own:
    a fake server in memory, or with TEST_REDIS_URL that Redis. Its database (the number at the end of the URL) is
    emptied before and after the test, so point it at one nothing else uses."""
    url = os.getenv("TEST_REDIS_URL")
    if not url:
        import fakeredis

        server = fakeredis.FakeServer()
        yield lambda decode_responses=False: fakeredis.FakeRedis(server=server, decode_responses=decode_responses)
        return
    import redis

    clients = []

    def connect(decode_responses=False):
        clients.append(redis.Redis.from_url(url, decode_responses=decode_responses))
        return clients[-1]

    connect().flushdb()
    yield connect
    connect().flushdb()
    for client in clients:
        client.close()


@pytest.fixture
def api_redis(redis_server, monkeypatch):
    """The API's invite codes, limits, answer slots and profiles on the test Redis (redis_server), with room for every
    test's questions. Returns the client, to make other sizes: AnswerSlots(api_redis, 1, 60, per_student=1)."""
    import ragapp.api as api
    from ragapp.answer_slots import AnswerSlots
    from ragapp.invites import Invites
    from ragapp.limits import QuestionLimits
    from ragapp.profile_store import ProfileStore

    client = redis_server(decode_responses=True)
    monkeypatch.setattr(api, "_answer_slots", AnswerSlots(client, 2, 60, per_student=1))
    monkeypatch.setattr(api, "_limits", QuestionLimits(client, 100, 1000, 10000))
    monkeypatch.setattr(api, "_invites", Invites(client))
    store = ProfileStore(client)
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield client
    api.app.dependency_overrides.clear()
