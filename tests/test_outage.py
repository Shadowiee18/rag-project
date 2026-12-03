"""Which errors count as a server being down (outage.server_problem): the LLM retries those, the API answers 503."""

import httpx
import ollama
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException

from ragapp.outage import server_problem


def qdrant_unreachable() -> Exception:
    """As Qdrant's client raises it: its own error, raised while handling the network error."""
    try:
        try:
            raise httpx.ConnectError("[Errno 111] Connection refused")
        except Exception as error:
            raise ResponseHandlingException(error)
    except ResponseHandlingException as wrapped:
        return wrapped


@pytest.mark.parametrize("error", [
    ConnectionError("Failed to connect to Ollama"),  # what the ollama client raises for a refused connection
    httpx.ReadTimeout("timed out"),
    ollama.ResponseError("model runner crashed", 500),
    ollama.ResponseError("busy", 429),
    qdrant_unreachable(),
])
def test_a_network_failure_or_a_5xx_is_a_server_problem(error):
    assert server_problem(error)


@pytest.mark.parametrize("error", [
    ollama.ResponseError("model 'x' not found", 404),
    ValueError("a bug"),
    KeyError("text"),
])
def test_a_request_error_or_a_bug_is_not(error):
    assert not server_problem(error)
