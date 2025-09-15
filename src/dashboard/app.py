from pathlib import Path
import json
import os
from typing import Any, Dict

import pandas as pd
import requests
import streamlit as st

from src.training.train_model import train_model, save_artifacts
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType
import mlflow


DEFAULT_API_BASE = os.getenv("API_BASE_URL", "http://api:8000")
api_base = st.sidebar.text_input("API base URL", DEFAULT_API_BASE)
PREDICT_URL = f"{api_base}/predict"
RELOAD_URL = f"{api_base}/reload-model"

DEFAULT_MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", mlflow.get_tracking_uri() or "")
tracking_uri_input = st.sidebar.text_input("MLflow tracking URI", DEFAULT_MLFLOW_URI)
tracking_uri = tracking_uri_input.strip() or DEFAULT_MLFLOW_URI
if tracking_uri:
    mlflow.set_tracking_uri(tracking_uri)
current_tracking_uri = mlflow.get_tracking_uri()

st.title("House Price Dashboard")

st.header("Train model")
if st.button("Train model"):
    progress_bar = st.progress(0)
    with st.spinner("Training model..."):
        model, metrics, features, feature_stats = train_model(progress_callback=progress_bar.progress)
        save_artifacts(model, features, feature_stats)
        requests.post(RELOAD_URL)
    st.success("Training complete!")
    st.json(metrics)

st.header("Make predictions")
file = st.file_uploader("Upload CSV with house features", type=["csv"])
if file is not None:
    data = pd.read_csv(file)
    st.write("Data preview:", data.head())
    if st.button("Predict"):
        results = []
        for _, row in data.iterrows():
            response = requests.post(PREDICT_URL, json=row.to_dict())
            if response.status_code == 200:
                results.append(response.json())
            else:
                results.append({"predicted_price": None, "error": response.text})
        pred_df = pd.concat([data.reset_index(drop=True), pd.DataFrame(results)], axis=1)
        st.write("Predictions", pred_df)


st.header("Manual API tester")
st.write("Use this section to manually call API endpoints and inspect request/response.")


def load_sample_row(path: str = "data/future_unseen_examples.csv") -> Dict[str, Any]:
    """Load a representative sample row from disk, return fallback if not available."""
    try:
        return pd.read_csv(path, dtype={"zipcode": str}).iloc[0].to_dict()
    except Exception:
        return {"bedrooms": 3, "bathrooms": 2, "sqft_living": 2000, "zipcode": "98178"}


def default_payloads(sample_row: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return default payloads for the supported endpoints."""
    full = {
        "bedrooms": float(sample_row.get("bedrooms", 3.0)),
        "bathrooms": float(sample_row.get("bathrooms", 2.0)),
        "sqft_living": float(sample_row.get("sqft_living", 2000.0)),
        "sqft_lot": float(sample_row.get("sqft_lot", 5000.0)),
        "floors": float(sample_row.get("floors", 1.0)),
        "waterfront": int(sample_row.get("waterfront", 0)),
        "view": int(sample_row.get("view", 0)),
        "condition": int(sample_row.get("condition", 3)),
        "grade": int(sample_row.get("grade", 7)),
        "sqft_above": float(sample_row.get("sqft_above", 1500.0)),
        "sqft_basement": float(sample_row.get("sqft_basement", 500.0)),
        "yr_built": int(sample_row.get("yr_built", 1990)),
        "yr_renovated": int(sample_row.get("yr_renovated", 0)),
        "lat": float(sample_row.get("lat", 47.5)),
        "long": float(sample_row.get("long", -122.3)),
        "sqft_living15": float(sample_row.get("sqft_living15", 1600.0)),
        "sqft_lot15": float(sample_row.get("sqft_lot15", 5000.0)),
        "zipcode": str(sample_row.get("zipcode", "98178")),
    }
    minimal = {
        "bedrooms": float(sample_row.get("bedrooms", 3.0)),
        "bathrooms": float(sample_row.get("bathrooms", 2.0)),
        "sqft_living": float(sample_row.get("sqft_living", 2000.0)),
        "sqft_lot": float(sample_row.get("sqft_lot", 5000.0)),
        "floors": float(sample_row.get("floors", 1.0)),
        "sqft_above": float(sample_row.get("sqft_above", 1500.0)),
        "sqft_basement": float(sample_row.get("sqft_basement", 500.0)),
        "zipcode": str(sample_row.get("zipcode", "98178")),
    }
    return {"/predict": full, "/predict-minimal": minimal, "/reload-model": {}}


def parse_json(text: str) -> Any:
    """Safely parse JSON text; return None on error."""
    try:
        return json.loads(text)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def fetch_experiments(tracking_uri_value: str | None) -> list[dict[str, str]]:
    """Return active MLflow experiments for the configured tracking URI."""
    client = MlflowClient(tracking_uri=tracking_uri_value)
    experiments = client.search_experiments(view_type=ViewType.ACTIVE_ONLY)
    return [
        {
            "experiment_id": exp.experiment_id,
            "name": exp.name,
        }
        for exp in experiments
    ]


@st.cache_data(show_spinner=False)
def fetch_recent_runs(
    tracking_uri_value: str | None, experiment_id: str, limit: int
) -> pd.DataFrame:
    """Return the most recent runs for a given experiment."""
    client = MlflowClient(tracking_uri=tracking_uri_value)
    runs = client.search_runs(
        [experiment_id],
        run_view_type=ViewType.ACTIVE_ONLY,
        order_by=["attributes.start_time DESC"],
        max_results=limit,
    )

    records: list[dict[str, Any]] = []
    for run in runs:
        info = run.info
        data = run.data
        start_time = (
            pd.to_datetime(info.start_time, unit="ms") if info.start_time else pd.NaT
        )
        end_time = pd.to_datetime(info.end_time, unit="ms") if info.end_time else pd.NaT
        record: dict[str, Any] = {
            "run_id": info.run_id,
            "experiment_id": info.experiment_id,
            "run_name": data.tags.get("mlflow.runName", ""),
            "status": info.status,
            "start_time": start_time,
            "end_time": end_time,
        }
        record.update(data.metrics)
        for key, value in data.params.items():
            record[f"param_{key}"] = value
        records.append(record)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    df = df.sort_values("start_time", ascending=False)
    df["duration_sec"] = (df["end_time"] - df["start_time"]).dt.total_seconds()
    return df


@st.cache_data(show_spinner=False)
def fetch_artifact_path(
    tracking_uri_value: str | None, run_id: str, artifact_name: str
) -> str | None:
    """Download an artifact for a run and return the local path if available."""
    client = MlflowClient(tracking_uri=tracking_uri_value)
    try:
        local_path = client.download_artifacts(run_id, artifact_name)
    except Exception:
        return None

    path_obj = Path(local_path)
    if path_obj.exists():
        return str(path_obj)
    return None


def run_label_from_df(runs_df: pd.DataFrame, run_id: str) -> str:
    """Return a human-friendly label for a run ID based on dataframe contents."""
    if runs_df.empty:
        return run_id

    matches = runs_df[runs_df["run_id"] == run_id]
    if matches.empty:
        return run_id

    row = matches.iloc[0]
    name = row.get("run_name") or run_id
    start_time = row.get("start_time")
    if isinstance(start_time, pd.Timestamp) and not pd.isna(start_time):
        timestamp = start_time.strftime("%Y-%m-%d %H:%M")
        return f"{name} ({timestamp})"
    return str(name)


sample = load_sample_row()
st.subheader("Sample data")
st.json(sample)

endpoint = st.selectbox("Endpoint", ["/predict", "/predict-minimal", "/reload-model"]) 
payloads = default_payloads(sample)
raw_default = json.dumps(payloads.get(endpoint, {}), indent=2)

raw_body = st.text_area("Request JSON body (edit as needed)", value=raw_default, height=180)

if st.button("Run manual test"):
    full_url = f"{api_base}{endpoint}"
    st.write("Request URL:", full_url)
    try:
        if endpoint == "/reload-model":
            resp = requests.post(full_url)
        else:
            payload = parse_json(raw_body)
            if payload is None:
                st.error("Invalid JSON body — please fix and retry.")
            else:
                resp = requests.post(full_url, json=payload)

        st.write("Status code:", resp.status_code)
        try:
            st.json(resp.json())
        except Exception:
            st.text(resp.text)
    except Exception as exc:
        st.error(f"Request failed: {exc}")


st.header("MLflow experiment runs")
st.caption(f"Tracking URI: {current_tracking_uri}")

try:
    experiments_data = fetch_experiments(current_tracking_uri)
except Exception as exc:
    st.error(f"Could not load experiments from MLflow: {exc}")
    experiments_data = []

if experiments_data:
    experiments_data = sorted(experiments_data, key=lambda item: item["name"].lower())
    experiment_options = {
        f"{item['name']} ({item['experiment_id']})": item["experiment_id"]
        for item in experiments_data
    }

    selected_experiment_label = st.selectbox(
        "Select experiment",
        options=list(experiment_options.keys()),
    )
    selected_experiment_id = experiment_options[selected_experiment_label]

    max_runs = st.slider(
        "Number of recent runs",
        min_value=1,
        max_value=50,
        value=10,
        help="Adjust how many recent runs to retrieve from MLflow.",
    )

    try:
        runs_df = fetch_recent_runs(current_tracking_uri, selected_experiment_id, max_runs)
    except Exception as exc:
        st.error(f"Unable to load runs for experiment {selected_experiment_id}: {exc}")
        runs_df = pd.DataFrame()

    if runs_df.empty:
        st.info("No runs found for the selected experiment.")
    else:
        finished_df = runs_df[runs_df["status"] == "FINISHED"].copy()
        if finished_df.empty:
            st.info("No finished runs available with metrics yet.")
        else:
            runs_df = finished_df
            metric_columns = [
                col
                for col in ["rmse_holdout", "mae_holdout", "r2_holdout", "best_cv_rmse"]
                if col in runs_df.columns
            ]

            display_df = runs_df.copy()
            if "start_time" in display_df.columns:
                display_df["start_time"] = display_df["start_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
            if "end_time" in display_df.columns:
                display_df["end_time"] = display_df["end_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
            if "duration_sec" in display_df.columns:
                display_df["duration_sec"] = display_df["duration_sec"].round(2)

            preferred_order = ["run_id", "run_name", "status", "start_time", "duration_sec"]
            preferred_order.extend(metric_columns)
            remaining_cols = [
                col for col in display_df.columns if col not in preferred_order
            ]
            ordered_columns = [col for col in preferred_order if col in display_df.columns]
            display_df = display_df[ordered_columns + remaining_cols]

            st.dataframe(display_df, use_container_width=True)

            run_ids = runs_df["run_id"].tolist()
            comparison_ids = st.multiselect(
                "Select runs to compare",
                options=run_ids,
                format_func=lambda rid: run_label_from_df(runs_df, rid),
            )

            if comparison_ids:
                comparison_df = runs_df[runs_df["run_id"].isin(comparison_ids)]
                if not comparison_df.empty:
                    st.subheader("Metrics comparison")
                    if metric_columns:
                        comparison_metrics = comparison_df.set_index("run_id")[metric_columns]
                        comparison_metrics = comparison_metrics.apply(
                            pd.to_numeric, errors="coerce"
                        )
                        st.dataframe(comparison_metrics)
                        st.bar_chart(comparison_metrics)
                    else:
                        st.info("No comparable metrics logged for the selected runs.")

            diagnostic_run_id = st.selectbox(
                "Run for diagnostic plots",
                options=run_ids,
                format_func=lambda rid: run_label_from_df(runs_df, rid),
            )

            if diagnostic_run_id:
                st.subheader("Diagnostic plots")
                selected_run = runs_df[runs_df["run_id"] == diagnostic_run_id]
                if not selected_run.empty and metric_columns:
                    metrics_summary = {
                        metric: float(selected_run.iloc[0][metric])
                        for metric in metric_columns
                        if metric in selected_run.columns
                        and pd.notna(selected_run.iloc[0][metric])
                    }
                    if metrics_summary:
                        st.write("Metrics", metrics_summary)

                parity_path = fetch_artifact_path(
                    current_tracking_uri, diagnostic_run_id, "parity.png"
                )
                residuals_path = fetch_artifact_path(
                    current_tracking_uri, diagnostic_run_id, "residuals.png"
                )

                parity_col, residual_col = st.columns(2)
                with parity_col:
                    if parity_path:
                        st.image(parity_path, caption="Parity plot", use_column_width=True)
                    else:
                        st.info("Parity plot not available for this run.")
                with residual_col:
                    if residuals_path:
                        st.image(residuals_path, caption="Residuals histogram", use_column_width=True)
                    else:
                        st.info("Residuals plot not available for this run.")
else:
    st.info("No MLflow experiments available to display.")
