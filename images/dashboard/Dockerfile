FROM python:3.12-slim AS builder

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim

# Create non-root user
RUN useradd -m --uid 1000 appuser

WORKDIR /app

# Copy dependencies from builder stage
COPY --from=builder /install /usr/local

# Set environment variables
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

# Copy project sources (order by change frequency for better cache)
COPY src/ ./src/
COPY data/ ./data/
COPY model/ ./model/
COPY src/dashboard/app.py ./app.py

# Change ownership to appuser
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
