FROM python:3.12-slim AS builder

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim

# Install system dependencies and create user in single layer
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m --uid 1000 appuser

WORKDIR /app

# Copy dependencies from builder stage
COPY --from=builder /install /usr/local

# Set environment variables early for better caching
ENV MLFLOW_TRACKING_URI=http://mlflow:5000 \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

# Copy source code (most likely to change, copy last for better cache)
COPY src/ ./src/
COPY data/ ./data/
COPY model/ ./model/

# Change ownership of copied files to appuser
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
