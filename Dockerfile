# syntax=docker/dockerfile:1.7
# Multi-stage image for the API, dashboard and streaming services.

FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --prefix=/install ".[api,mlops,optim,stream,dashboard,copilot]"

FROM python:3.12-slim AS runtime
LABEL org.opencontainers.image.title="smart-maintenance-ai" \
      org.opencontainers.image.description="AI predictive maintenance and CMMS platform" \
      org.opencontainers.image.licenses="MIT"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src \
    SM_DATA_DIR=/app/data SM_MODELS_DIR=/app/models \
    SM_DATABASE_URL=sqlite:////app/state/smart_maintenance.db \
    SM_MLFLOW_TRACKING_URI=sqlite:////app/state/mlflow.db
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
COPY --from=builder /install /usr/local
WORKDIR /app
COPY --chown=app:app src ./src
COPY --chown=app:app dashboard ./dashboard
COPY --chown=app:app docs/manuals ./docs/manuals
RUN mkdir -p data models state && chown -R app:app /app
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["python", "-m", "smart_maintenance.api"]
