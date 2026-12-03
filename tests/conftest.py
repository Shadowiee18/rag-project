"""Shared test setup. Runs before any test module imports ragapp.

Tests never send traces: a developer's .env may say TRACING=1, and api.py installs the real OTLP exporter as
OpenTelemetry's one global tracer provider at import, which would hide the in-memory provider the tracing tests use.
An environment variable wins over .env (config.load_env_file never overrides one that is set).

Tests never query Qdrant for neighbour chunks (NEIGHBOURS=1 is the default): the lookup finds no neighbours, so a
pipeline test's passages are its own chunks. test_neighbours.py replaces it with a made-up page. Nor for the block
page the student line's week plan comes from: no page, so no plan (test_block_filter.py gives it a timeline).

Every test starts with the LLM server counting as up (a fresh llm.breaker), and without the pause before a retry.
"""

import os

import pytest

os.environ["TRACING"] = "0"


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
