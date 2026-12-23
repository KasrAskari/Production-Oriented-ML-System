import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix)

from mlflow_tracking.config import TRACKING_URI, EXPERIMENT_NAME
from mlflow_tracking.data import load_dataset, split_dataset
from mlflow_tracking.model import create_model


def run_training_experiment(C=1.0, max_iter=1000, run_name=None):
    # Configure MLflow
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load and split dataset
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    # Create model
    model = create_model(C=C, max_iter=max_iter)

    if run_name is None:
        run_name = f"logistic-regression-C-{C}"

    with mlflow.start_run(run_name=run_name) as run:

        # Log parameters
        mlflow.log_params({
            "model_type": "LogisticRegression",
            "C": C,
            "max_iter": max_iter,
            "random_state": 42,
            "test_size": 0.2,
            "dataset": "Breast Cancer Wisconsin"})

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        predictions = model.predict(X_test)

        # Evaluate model
        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, pos_label=0, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, pos_label=0, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions, pos_label=0, zero_division=0
            )
        }

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log tags
        mlflow.set_tags({
            "model_type": "classification",
            "stage": "hyperparameter-experiment",
            "dataset": "breast-cancer-wisconsin"})

        # Infer model signature
        signature = infer_signature(
            X_train,
            model.predict(X_train))

        # Log trained model
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=X_train.head(5))

        print(f"\nRun: {run_name}")
        print(f"Run ID: {run.info.run_id}")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        print(f"Model URI: {model_info.model_uri}")

        return run.info.run_id, metrics