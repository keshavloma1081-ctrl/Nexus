FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Dependencies layer (cached unless pyproject.toml changes) ─────────────────
COPY pyproject.toml .
RUN pip install --no-cache-dir \
    anthropic \
    fastapi \
    "uvicorn[standard]" \
    pydantic \
    pydantic-settings \
    httpx \
    tenacity \
    structlog \
    numpy \
    rich \
    typer \
    beautifulsoup4 \
    lxml \
    markdownify \
    aiofiles \
    opentelemetry-api \
    opentelemetry-sdk

# ── Source layer ──────────────────────────────────────────────────────────────
COPY nexus/ ./nexus/
COPY MEMO.md README.md ./

# Create runtime directories
RUN mkdir -p artifacts .nexus_sessions

# ── Runtime ───────────────────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LOG_LEVEL=INFO \
    ARTIFACT_DIR=/app/artifacts \
    SESSION_DIR=/app/.nexus_sessions

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "uvicorn", "nexus.api.app:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
