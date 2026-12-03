"""GET /health: can the API answer a question right now?

A question needs three services: Qdrant (the three search collections), Ollama (the embedding model, and the
answering model when LLM_BACKEND=ollama) and the LLM server (BUas: it must serve LLM_MODEL). Each check is a cheap
read (list collections / models), never a generation call. Results are kept for CACHE_SECONDS, so frequent polling
(uptime checks, a load balancer) does not turn into traffic on the shared LLM server, and refreshed in the
background (health()), so no request waits for a check.

This is the full ("readiness") check. Whether the API process itself is up is GET /health/live (api.py), which asks
no other service.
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

_cache: dict = {"at": float("-inf"), "result": None, "refreshing": False}
_lock = threading.Lock()  # held only to read or set _cache's fields, never during a check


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


def refresh() -> dict:
    """Run every check now and keep the result: {"status": "ok" | "unavailable", "checks": {name: {"ok": bool,
    "error"?: str}}}. Takes up to ~30 s while a service is down (each check has its own timeout)."""
    checks = {name: _run(check) for name, check in CHECKS.items()}
    result = {"status": "ok" if all(c["ok"] for c in checks.values()) else "unavailable", "checks": checks}
    _cache.update(at=time.monotonic(), result=result)
    return result


def _refresh_in_background() -> None:
    try:
        refresh()
    finally:
        with _lock:
            _cache["refreshing"] = False


def health() -> dict | None:
    """The last result at once, never waiting for the services: refresh()'s result plus "age_s" (seconds since it
    was checked), or None before the first check is done. When the result is older than CACHE_SECONDS, one thread
    refreshes it in the background (never more than one at a time) and requests meanwhile get the old result. So a
    burst of /health calls while a service is down costs one check, and no request (or worker thread) waits on it."""
    with _lock:
        stale = time.monotonic() - _cache["at"] > CACHE_SECONDS
        if stale and not _cache["refreshing"]:
            _cache["refreshing"] = True
            threading.Thread(target=_refresh_in_background, name="health-refresh", daemon=True).start()
        result, at = _cache["result"], _cache["at"]
    return None if result is None else result | {"age_s": round(time.monotonic() - at)}
