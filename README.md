# Housing Price

## Table of Contents

* [Overview](#overview)
* [Solution Architecture](#solution-architecture)
* [Available Data](#available-data)
* [How the Model Works](#how-the-model-works)
* [Prediction REST Service](#prediction-rest-service)
* [Operational Dashboard](#operational-dashboard)
* [Monitoring and MLOps](#monitoring-and-mlops)
* [Scripts and Automated Tests](#scripts-and-automated-tests)
* [How to Run](#how-to-run)
* [Model Update Flow](#model-update-flow)
* [Reference Results](#reference-results)
* [Suggested Next Steps](#suggested-next-steps)
* [License](#license)

## Overview

Sound Realty needed to speed up property price estimation in the Seattle area. The project delivers a complete machine learning solution combining data preparation, training, monitoring, and publishing of a regression model via API. The service automatically enriches incoming data with demographic statistics by ZIP code, allowing brokers to obtain reliable predictions with minimal operational friction.

## Solution Architecture

* **Data pipeline**: loads historical sales and demographic data, consolidates them by ZIP code, and handles missing values to feed the model.
* **Model training**: Random Forest wrapped in a `Pipeline` with `RobustScaler`, hyperparameter search, and automatic tracking in MLflow. Metrics and artifacts are versioned on disk for later reuse.
* **FastAPI API**: exposes prediction, health, and Prometheus metrics endpoints, logs telemetry, and allows reloading models in production without restarting the service.
* **Model loader**: ensures the correct version is available, performs *feature engineering* (merge with demographics), and fills gaps using statistics calculated during training.
* **Streamlit dashboard**: supports retraining, batch upload, and inspection of MLflow runs, serving as an operational panel for data and business teams.

## Available Data

* `data/kc_house_data.csv`: sales history with property attributes and target price.
* `data/zipcode_demographics.csv`: population and median income by ZIP code for feature enrichment.
* `data/future_unseen_examples.csv`: batch of future properties used for tests and demos.

Files are read with a controlled schema, joined on `zipcode`, and missing values are imputed with the median, ensuring consistency between training and production.

## How the Model Works

1. **Loading and preprocessing**: select relevant columns, join with demographics, and handle nulls using robust statistics.
2. **Training**: 80/20 holdout split, fit a `RandomForestRegressor` with `RobustScaler`, and perform a limited random search to balance computational cost and performance.
3. **Metrics and artifacts**: compute RMSE, MAE, and R² on holdout, generate diagnostic plots, and save `model.pkl`, `model_features.json`, and `feature_stats.json` for serving reliable predictions.
4. **Tracking**: every run is logged in MLflow with parameters, metrics, input signature, and analysis artifacts.

### Observed Performance

A quick run produces the following indicators on the holdout test set:

| Metric | Value      |
| ------ | ---------- |
| RMSE   | 216,256.71 |
| MAE    | 103,124.37 |
| R²     | 0.6906     |

These serve as a baseline for future improvements.

## Prediction REST Service

The FastAPI service runs on `uvicorn` and provides:

* `GET /health`: returns application status and loaded model version for basic monitoring.
* `POST /predict`: accepts all original columns and automatically adds demographics before calling the model.
* `POST /predict-minimal`: requires only a minimal subset of property attributes, useful for quick integrations.
* `POST /reload-model`: reloads the desired version without stopping the process, enabling canary or *blue/green* deployments.
* `GET /metrics`: exposes counters and latency histograms in Prometheus format for standardized observability.

The model loader enriches the payload with ZIP code population and income, orders fields according to `model_features.json`, and uses medians to fill missing values, maintaining stability in production.

### Minimal Request Example

```bash
curl -X POST "http://localhost:8000/predict-minimal" \
  -H "Content-Type: application/json" \
  -d '{
        "bedrooms": 3,
        "bathrooms": 2,
        "sqft_living": 1800,
        "sqft_lot": 5000,
        "floors": 1,
        "sqft_above": 1700,
        "sqft_basement": 100,
        "zipcode": "98178"
      }'
```

## Operational Dashboard

The Streamlit app centralizes day-to-day operations:

* **Retrain**: triggers `train_model`, displays real-time progress, and reloads the API once finished.
* **Batch predictions**: upload a CSV, send each row to `/predict`, and consolidate responses in a table.
* **Manual tests**: build standard payloads for each endpoint, allowing manual inspection of requests and responses.
* **Observability**: query MLflow experiments, list recent runs, compare metrics, and display artifacts like parity plots and residual histograms.

## Monitoring and MLOps

* **API metrics**: counters and histograms are recorded via `prometheus_client`, ready for Prometheus/Grafana collection.
* **Drift detection**: a dedicated utility checks mean shifts per feature using training statistics, enabling preventive alerts.
* **Centralized MLflow**: available locally via Docker, with SQLite backend and artifact storage configured in a dedicated container.
* **Reproducible containers**: API image trains the model during *build* and exposes a healthcheck; dashboard replicates source code and experiment results for offline navigation.
* **Orchestration**: `docker-compose` publishes API (8000), dashboard (8501), and MLflow (5000), sharing data/model volumes across services.

## Scripts and Automated Tests

* `scripts/predict_examples.py`: sends real examples from `future_unseen_examples.csv` to `/predict`, useful for post-deploy smoke tests.
* `pytest`: suite covers API (including fallback for invalid ZIP codes), data pipeline, training, dashboard, and utilities, ensuring minimal regression before updates.

## How to Run

### Local environment (Python or Conda)

1. **Prepare dependencies**

   ```bash
   conda env create -f conda_environment.yml
   conda activate housing
   # or
   pip install -r requirements.txt
   ```
2. **Train the model** (optional: the server does this automatically if artifacts are missing)

   ```bash
   python -m src.training.train_model
   ```
3. **Start the API**

   ```bash
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000
   ```
4. **Open the dashboard**

   ```bash
   streamlit run src/dashboard/app.py
   ```
5. **Explore experiments (optional)**

   ```bash
   mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5000
   ```
6. **Validate end-to-end flow**

   ```bash
   python scripts/predict_examples.py
   ```

### Containerized environment (Docker Compose)

1. **Build and start everything**

   ```bash
   docker-compose up --build
   ```
2. **Default access points**

   * API: `http://localhost:8000`
      * Swagger Documentation: `http://localhost:8000/docs`
   * Dashboard: `http://localhost:8501`
   * MLflow: `http://localhost:5000`

Shared volumes (`data/`, `model/`, `.mlruns/`) ensure artifact persistence across restarts.

## Model Update Flow

* Running training again via dashboard or CLI creates a new version and updates artifact files.
* Calling `POST /reload-model?version=<new-version>` loads the freshly trained model without interrupting ongoing requests.
* If the requested version does not exist, the loader automatically triggers training to prevent endpoint downtime.

## Reference Results

The holdout indicators (RMSE, MAE, R²) should be monitored in every iteration. Regressions can be spotted through the dashboard (run comparison) and automated test suite before deployments.

## Suggested Next Steps

* Integrate the drift detection utility with the monitoring pipeline to trigger proactive alerts when feature profiles change.
* Expand hyperparameter search or add additional algorithms (e.g., gradient boosting) while reusing the same pipeline and tracking infrastructure.
* Add API load tests using the examples script as a base to automate performance validations.

## License

This project is distributed under the Apache 2.0 license. See the [`LICENSE`](LICENSE) file for details.