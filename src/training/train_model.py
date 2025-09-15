"""Script to train the house price prediction model."""
from __future__ import annotations

import json
import os
import pathlib
import pickle
from typing import Callable, Tuple

import mlflow
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import matplotlib.pyplot as plt
import tempfile
import os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.data.data_pipeline import load_and_merge_data, preprocess_data

MODEL_DIR = pathlib.Path("model")

# Configure MLflow tracking URI from environment variable
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))


def train_model(
    progress_callback: Callable[[int], None] | None = None,
    quick_mode: bool = True,
    cv_folds: int = 5,
    n_estimators: int | None = None,
    search_type: str = "random",
    param_search: dict | None = None,
    n_iter: int = 10,
    config_path: str | None = None,
) -> Tuple[Pipeline, dict, list[str], dict]:
    """Train model and return it alongside evaluation metrics and features.

    Parameters
    ----------
    progress_callback:
        Optional callable receiving an integer from 0-100 indicating training
        progress. Used by the dashboard to display a progress bar.
    """
    # Allow overriding options via configuration file
    if config_path:
        cfg = json.load(open(config_path))
        search_type = cfg.get("search_type", search_type)
        param_search = cfg.get("param_search", param_search)
        n_iter = cfg.get("n_iter", n_iter)

    # quick-mode reduces work for local dev
    if n_estimators is None:
        n_estimators = 50 if quick_mode else 200

    if param_search is None:
        # default: search over number of estimators
        param_search = {"regressor__n_estimators": [n_estimators]}

    if quick_mode:
        cv_folds = max(2, min(cv_folds, 3))
        if search_type == "random":
            n_iter = 1

    # ensure n_iter does not exceed total parameter combinations
    if search_type == "random":
        space = 1
        for v in param_search.values():
            if isinstance(v, (list, tuple, set)):
                space *= len(v)
        n_iter = min(n_iter, space)

    if progress_callback:
        progress_callback(0)
    df = load_and_merge_data()
    if progress_callback:
        progress_callback(10)
    X, y = preprocess_data(df)
    if progress_callback:
        progress_callback(25)

    # compute feature statistics for missing-value imputation
    feature_stats = X.agg(["mean", "median"]).T.to_dict()

    # holdout split for final evaluation
    X_train_full, X_holdout, y_train_full, y_holdout = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    if progress_callback:
        progress_callback(35)

    # build pipeline and perform hyperparameter search
    base_pipeline = Pipeline(
        [("scaler", RobustScaler()), ("regressor", RandomForestRegressor(random_state=42))]
    )

    if search_type == "grid":
        search = GridSearchCV(
            base_pipeline,
            param_grid=param_search,
            cv=cv_folds,
            n_jobs=-1,
            scoring="neg_mean_squared_error",
        )
    else:
        search = RandomizedSearchCV(
            base_pipeline,
            param_distributions=param_search,
            n_iter=n_iter,
            cv=cv_folds,
            n_jobs=-1,
            random_state=42,
            scoring="neg_mean_squared_error",
        )

    with mlflow.start_run() as run:
        mlflow.log_param("model", "RandomForestRegressor")
        mlflow.log_param("cv_folds", cv_folds)
        mlflow.log_param("quick_mode", quick_mode)
        mlflow.log_param("search_type", search_type)
        mlflow.log_param("n_iter", n_iter)

        search.fit(X_train_full, y_train_full)

        if progress_callback:
            progress_callback(80)

        best_pipeline = search.best_estimator_

        # evaluate on holdout
        preds_holdout = best_pipeline.predict(X_holdout)
        rmse = float(mean_squared_error(y_holdout, preds_holdout) ** 0.5)
        mae = float(mean_absolute_error(y_holdout, preds_holdout))
        r2 = float(r2_score(y_holdout, preds_holdout))

        metrics = {"rmse": rmse, "mae": mae, "r2": r2}

        mlflow.log_params(search.best_params_)
        mlflow.log_metric("best_cv_rmse", float((-search.best_score_) ** 0.5))
        mlflow.log_metric("rmse_holdout", rmse)
        mlflow.log_metric("mae_holdout", mae)
        mlflow.log_metric("r2_holdout", r2)
        mlflow.log_dict(metrics, "metrics.json")

        # create and log diagnostic plots
        try:
            tmpdir = tempfile.mkdtemp()

            # parity plot
            fig, ax = plt.subplots()
            ax.scatter(y_holdout, preds_holdout, alpha=0.6)
            ax.plot([y_holdout.min(), y_holdout.max()], [y_holdout.min(), y_holdout.max()], 'r--')
            ax.set_xlabel('True')
            ax.set_ylabel('Predicted')
            ax.set_title('Parity plot')
            parity_path = os.path.join(tmpdir, 'parity.png')
            fig.savefig(parity_path)
            plt.close(fig)
            mlflow.log_artifact(parity_path)

            # residuals
            residuals = y_holdout - preds_holdout
            fig, ax = plt.subplots()
            ax.hist(residuals, bins=30)
            ax.set_title('Residuals histogram')
            residuals_path = os.path.join(tmpdir, 'residuals.png')
            fig.savefig(residuals_path)
            plt.close(fig)
            mlflow.log_artifact(residuals_path)

            # feature importances (if available)
            try:
                importances = best_pipeline.named_steps['regressor'].feature_importances_
                feat_names = X.columns.tolist()
                fi = dict(sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True))
                fi_path = os.path.join(tmpdir, 'feature_importances.json')
                import json as _json
                _json.dump(fi, open(fi_path, 'w'), indent=2)
                mlflow.log_artifact(fi_path)
            except Exception:
                # some regressors may not expose importances
                pass
        except Exception:
            pass

        # log model with signature and input example
        try:
            X_sample = X_train_full.head(5)
            signature = infer_signature(X_sample, best_pipeline.predict(X_sample))
            mlflow.sklearn.log_model(best_pipeline, "model", signature=signature, input_example=X_sample.head(1).to_dict(orient="records")[0])
        except Exception:
            # fallback: log without signature
            mlflow.sklearn.log_model(best_pipeline, "model")

    if progress_callback:
        progress_callback(100)

    return best_pipeline, metrics, X.columns.tolist(), feature_stats


def save_artifacts(
    model: Pipeline,
    features: list[str],
    feature_stats: dict,
    version: str | None = None,
) -> None:
    """Persist trained model, feature list and statistics to disk.

    Parameters
    ----------
    model:
        Trained pipeline to serialize.
    features:
        Ordered list of feature names expected by the model.
    feature_stats:
        Summary statistics used for missing-value imputation.
    version:
        Model version identifier. When ``None`` uses the ``MODEL_VERSION``
        environment variable or defaults to ``"v1"``.
    """
    if version is None:
        version = os.getenv("MODEL_VERSION", "v1")

    version_dir = MODEL_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)
    pickle.dump(model, open(version_dir / "model.pkl", "wb"))
    json.dump(
        {"features": features, "model_version": version},
        open(version_dir / "model_features.json", "w"),
    )
    json.dump(feature_stats, open(version_dir / "feature_stats.json", "w"))


def main() -> None:
    model, metrics, features, feature_stats = train_model()
    save_artifacts(model, features, feature_stats)
    print("Training metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
