"""Is an error a server being down? One answer for the whole app: the LLM's retry and breaker (llm.py) and the API's
503 (api.py) both ask server_problem()."""

import httpx
import openai


def server_problem(error: BaseException | None) -> bool:
    """A failure of a server or the network, not of the request: no connection, a timeout, 429 (too busy) or 5xx.
    The cause counts too, because client libraries wrap these errors in their own: Qdrant's client raises
    ResponseHandlingException while handling the network error, and Python keeps that error as __context__.
    A 4xx such as 404 (model not served) or 401 (wrong key) would fail again, and says nothing about the server."""
    while error is not None:
        # ConnectionError: also Ollama's "failed to connect"; APIConnectionError: also the OpenAI SDK's timeout
        if isinstance(error, (ConnectionError, TimeoutError, httpx.TransportError, openai.APIConnectionError)):
            return True
        status = getattr(error, "status_code", None)  # openai.APIStatusError, ollama.ResponseError, Qdrant's errors
        if isinstance(status, int) and (status == 429 or status >= 500):
            return True
        error = error.__cause__ or error.__context__
    return False
