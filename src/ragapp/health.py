"""GET /health: can the API answer a question right now?

A question needs three services: Qdrant (the three search collections), Ollama (the embedding model, and the
answering model when LLM_BACKEND=ollama) and the LLM server (BUas: it must serve LLM_MODEL). Each check is a cheap
read (list collections / models), never a generation call. Results are kept for CACHE_SECONDS, so frequent polling
(uptime checks, a load balancer) does not turn into traffic on the shared LLM server.
"""

import threading
import time

import httpx
import ollama

from ragapp import config
from ragapp.store import get_client

CACHE_SECONDS = 30
TIMEOUT_SECONDS = 5
LLM_SERVER_TIMEOUT_SECONDS = 20  # BUas takes ~10 s to list its models (measured 2026-12-02)

_cache: dict = {"at": float("-inf"), "result": None}
_lock = threading.Lock()


def check_qdrant() -> str:
    """"" when fine, else what is wrong (as for every check below). The three collections must exist and hold as
    many chunks: the reranker and the neighbour lookup find each search hit by its point id in the other two."""
    client = get_client()
    names = (config.COLLECTION, config.BM25_COLLECTION, config.COLBERT_COLLECTION)
    missing = [name for name in names if not client.collection_exists(name)]
    if missing:
        return f"collections missing: {', '.join(missing)}"
    counts = {name: client.count(name, exact=True).count for name in names}  # no filter: a cheap count
    if len(set(counts.values())) > 1:
        return "collections differ: " + ", ".join(f"{name} {n}" for name, n in counts.items()) + " chunks"
    return ""


def check_ollama() -> str:
    installed = {m.model for m in ollama.Client(timeout=TIMEOUT_SECONDS).list().models}
    needed = [config.EMBED_MODEL] + ([config.LLM_MODEL] if config.LLM_BACKEND == "ollama" else [])
    missing = [name for name in needed if name not in installed]
    return f"models not installed: {', '.join(missing)}" if missing else ""


def check_llm_server() -> str:
    if config.LLM_BACKEND == "ollama":
        return ""  # the answering model is checked with Ollama
    if not (config.BUAS_LLM_BASE_URL and config.BUAS_LLM_API_KEY):
        return "BUAS_LLM_BASE_URL / BUAS_LLM_API_KEY not set"
    response = httpx.get(config.BUAS_LLM_BASE_URL.rstrip("/") + "/models", timeout=LLM_SERVER_TIMEOUT_SECONDS,
                         headers={"Authorization": f"Bearer {config.BUAS_LLM_API_KEY}"})
    response.raise_for_status()
    served = {m["id"] for m in response.json().get("data", [])}
    return "" if config.LLM_MODEL in served else f"model {config.LLM_MODEL} not served"


CHECKS = {"qdrant": check_qdrant, "ollama": check_ollama, "llm_server": check_llm_server}


def _run(check) -> dict:
    try:
        problem = check()
    except Exception as error:  # a service that is down raises (connection refused, timeout, HTTP error)
        # The type (and HTTP status) only: the full message can contain internal addresses, and /health is public.
        status = getattr(getattr(error, "response", None), "status_code", None)
        problem = type(error).__name__ + (f" (HTTP {status})" if status else "")
    return {"ok": not problem} | ({"error": problem} if problem else {})


def _stale() -> bool:
    return _cache["result"] is None or time.monotonic() - _cache["at"] > CACHE_SECONDS


def health() -> dict:
    """{"status": "ok" | "unavailable", "checks": {name: {"ok": bool, "error"?: str}}}, cached CACHE_SECONDS.
    When the cache runs out, one request runs the checks; requests arriving meanwhile wait for its result
    instead of all asking the services at once."""
    if _stale():
        with _lock:
            if _stale():  # another request may have refreshed it while this one waited for the lock
                checks = {name: _run(check) for name, check in CHECKS.items()}
                status = "ok" if all(c["ok"] for c in checks.values()) else "unavailable"
                _cache.update(at=time.monotonic(), result={"status": status, "checks": checks})
    return _cache["result"]
