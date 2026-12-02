# The API: FastAPI + the RAG pipeline. `docker compose up -d` builds and starts it next to Qdrant.
# Course pages, downloaded models and secrets are NOT in the image: the API reads page text from Qdrant, and
# docker-compose.yml mounts models/ and passes .env, so the image can be shared without course material.
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv

# The API runs as an ordinary user, not root. /app/profiles is created here and owned by that user, so the
# profiles volume compose mounts on it starts out writable for it.
RUN useradd --create-home --uid 1000 app && mkdir -p /app/profiles && chown app /app/profiles

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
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
