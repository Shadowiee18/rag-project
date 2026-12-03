# The API: FastAPI + the RAG pipeline. `docker compose up -d` builds and starts it next to Qdrant.
# Course pages, downloaded models and secrets are NOT in the image: the API reads page text from Qdrant, and
# docker-compose.yml mounts models/ and passes .env, so the image can be shared without course material.
# Pinned by digest: a tag can be pushed again with other contents, a digest cannot (update both on purpose).
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /bin/uv

# The API runs as an ordinary user, not root. It writes no files: its state is in Redis and Qdrant.
RUN useradd --create-home --uid 1000 app

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# `python` and `uvicorn` are the app's own (uv's Docker guide), e.g. for `docker compose exec api python -m ragapp.invites`
ENV PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# Dependencies first, in their own layer: rebuilt only when uv.lock changes, not on every code change
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-dev

COPY pyproject.toml uv.lock ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

USER app
EXPOSE 8000
# --no-access-log: the app writes its own request log (logs.py), without the client address and query string
CMD ["/app/.venv/bin/uvicorn", "ragapp.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
