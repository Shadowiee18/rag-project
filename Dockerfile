# The API: FastAPI + the RAG pipeline. `docker compose up -d` builds and starts it next to Qdrant.
# Course pages, downloaded models and secrets are NOT in the image: docker-compose.yml mounts data/raw and models/
# and passes .env, so the image can be shared without course material.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv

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

EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "ragapp.api:app", "--host", "0.0.0.0", "--port", "8000"]
