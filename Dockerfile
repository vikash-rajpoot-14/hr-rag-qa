# syntax=docker/dockerfile:1
# HR-RAG API image: FastAPI + retrieval + LLM. No docling (that's ingestion only).
#
#   docker build -t hr-rag-api .
#   docker run --rm -p 8000:8000 --env-file .env \
#     -e HR_RAG_QDRANT_URL=http://host.docker.internal:6333 hr-rag-api

# ---------- Stage 1: build the virtualenv with uv ----------
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv

# Compile .pyc now so startup is faster; copy files instead of hardlinking from
# the cache mount; use the image's Python instead of downloading one.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# 1) Dependencies only. This layer is cached until pyproject.toml or uv.lock
#    changes, so editing your code doesn't reinstall every package.
#    --locked: fail if uv.lock is out of date instead of silently re-resolving.
#    --no-default-groups: skip the "ingest" group, i.e. no docling/torch.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups --no-install-project

# 2) Our own code. --no-editable installs it into the venv as a normal
#    package, so the final stage needs only the venv, not the source tree.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable

# ---------- Stage 2: small runtime image ----------
FROM python:3.13-slim

# Run as a non-root user: if the app is ever compromised, it can't modify the image.
RUN useradd --create-home --uid 10001 app

COPY --from=builder --chown=app:app /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER app
WORKDIR /app
EXPOSE 8000

# Config comes from environment variables (Kubernetes ConfigMap/Secret), not a
# .env file: none is copied into the image.
CMD ["uvicorn", "hr_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
