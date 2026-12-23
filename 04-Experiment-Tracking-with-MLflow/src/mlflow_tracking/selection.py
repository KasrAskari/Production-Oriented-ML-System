import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score)

from mlflow_tracking.config import TRACKING_URI, EXPERIMENT_NAME
from mlflow_tracking.data import load_dataset, split_dataset
from mlflow_tracking.logger import get_logger


logger = get_logger(__name__)


def select_best_model():
    logger.info("Starting best model selection.")

    mlflow.set_tracking_uri(TRACKING_URI)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        logger.error("Experiment not found: %s", EXPERIMENT_NAME)
        raise ValueError("Experiment not found.")

    logger.info(
        "Experiment found: %s (ID: %s)",
        experiment.name,
        experiment.experiment_id)

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.f1_score DESC"])

    if runs.empty:
        logger.error("No experiment runs found.")
        raise ValueError("No experiment runs found.")

    best_run = runs.iloc[0]
    best_run_id = best_run["run_id"]

    logged_models = mlflow.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"source_run_id = '{best_run_id}'",
        output_format="list")

    if not logged_models:
        logger.error(
            "No logged model found for the best run: %s",
            best_run_id)
        
        raise ValueError("No logged model found for the best run.")

    best_model_info = logged_models[0]
    model_uri = f"models:/{best_model_info.model_id}"

    best_model = mlflow.sklearn.load_model(model_uri)

    logger.info("Best model selected. Run ID: %s", best_run_id)
    logger.info("Model ID: %s", best_model_info.model_id)
    logger.info("Best F1-score: %.4f", best_run["metrics.f1_score"])

    print("\nBest Experiment Selected!")
    print(f"Run ID: {best_run_id}")
    print(f"Model ID: {best_model_info.model_id}")
    print(f"C: {best_run['params.C']}")
    print(f"F1-score: {best_run['metrics.f1_score']:.4f}")

    return best_model, best_run_id


def evaluate_best_model(model):
    logger.info("Starting best model evaluation.")

    X, y = load_dataset()

    _, X_test, _, y_test = split_dataset(X, y)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        )
    }

    print("\nLoaded Model Evaluation:")

    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    logger.info("Evaluation completed. Metrics: %s", metrics)

    return metrics