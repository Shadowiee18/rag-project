"""Shared test setup. Runs before any test module imports ragapp.

Tests never send traces: a developer's .env may say TRACING=1, and api.py installs the real OTLP exporter as
OpenTelemetry's one global tracer provider at import, which would hide the in-memory provider the tracing tests use.
An environment variable wins over .env (config.load_env_file never overrides one that is set).
"""

import os

os.environ["TRACING"] = "0"
