FROM python:3.12-alpine

# Install system dependencies in single layer
RUN apk add --no-cache \
    build-base \
    git \
    sqlite \
    && pip install --no-cache-dir mlflow[extras] sqlalchemy \
    && apk del build-base \
    && rm -rf /var/cache/apk/*

WORKDIR /opt/mlflow

# Create non-root user
RUN adduser -D -u 1000 mlflow
USER mlflow

EXPOSE 5000

ENTRYPOINT ["mlflow", "server", \
    "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
    "--default-artifact-root", "/mlflow", \
    "--host", "0.0.0.0", \
    "--port", "5000"]
