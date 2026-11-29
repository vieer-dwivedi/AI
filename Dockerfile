# syntax=docker/dockerfile:1.7
#
# Multistage build. uv and the build cache live only in the builder stages; every final image is
# python:3.12-slim + a copied virtualenv + the code it needs, running as a non-root user.
#
#   runtime  (default)  api + mock carrier         docker build --target runtime ...
#   console             runtime + Streamlit        docker build --target console ...
#   tools               runtime + PDF libs + seed  docker build --target tools ...  (one-off seed/ingest job)
#
# The LLM provider is chosen at build time (anthropic | openai | google | ollama):
#   docker build --build-arg LLM_EXTRA=google --target runtime -t dispatch-agent .
# Postgres and the Chroma vector DB are separate containers (see docker-compose.yml / docker-stack.yml).

# ---------- builder: resolve and install dependencies from uv.lock ----------
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /srv
ARG LLM_EXTRA=anthropic

# Only the dependency manifests are copied, so this layer is rebuilt only when dependencies change.
COPY pyproject.toml uv.lock .python-version ./

FROM builder AS venv-runtime
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra "$LLM_EXTRA"
# Bake the embedding model into the image: replicas never download it and the container needs no internet.
RUN HOME=/warm /srv/.venv/bin/python -c \
    "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warm up'])" \
    && rm -f /warm/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx.tar.gz

FROM builder AS venv-console
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra console

FROM builder AS venv-tools
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra "$LLM_EXTRA" --extra tools

# ---------- base of every final image ----------
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/srv/.venv/bin:$PATH"
RUN useradd --system --uid 10001 --create-home app \
    && mkdir -p /srv/traces && chown app:app /srv /srv/traces
WORKDIR /srv
EXPOSE 8000
USER app

# ---------- runtime: api + mock carrier ----------
FROM base AS runtime
COPY --from=venv-runtime --chown=app:app /srv/.venv /srv/.venv
COPY --from=venv-runtime --chown=app:app /warm/.cache/chroma /home/app/.cache/chroma
COPY --chown=app:app app ./app
COPY --chown=app:app mock_services ./mock_services
COPY --chown=app:app ingest ./ingest
COPY --chown=app:app policy.yaml ./
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------- console: Streamlit ops UI (talks to the api over HTTP only) ----------
FROM base AS console
COPY --from=venv-console --chown=app:app /srv/.venv /srv/.venv
COPY --chown=app:app ui ./ui
COPY --chown=app:app data/emails ./data/emails
EXPOSE 8501
CMD ["streamlit", "run", "ui/console.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]

# ---------- tools: seed Postgres, create the app tables, load the contracts into Chroma, then exit ----------
FROM base AS tools
COPY --from=venv-runtime --chown=app:app /warm/.cache/chroma /home/app/.cache/chroma
COPY --from=venv-tools --chown=app:app /srv/.venv /srv/.venv
COPY --chown=app:app app ./app
COPY --chown=app:app ingest ./ingest
COPY --chown=app:app data ./data
COPY --chown=app:app policy.yaml ./
CMD ["sh", "-c", "python data/seed.py --if-empty && python -m app.init_db && python -m ingest.contracts"]
