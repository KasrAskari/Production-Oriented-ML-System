import joblib
from sklearn.metrics import accuracy_score, classification_report

from ml_project.logger import logger
from ml_project.data import load_data
from ml_project.config import settings
from ml_project.model import build_model


def train_and_evaluate() -> dict:
    """Train the model, evaluate it, and save the artifact."""

    try:
        logger.info("Starting model training.")

        X_train, X_test, y_train, y_test = load_data(
            test_size=settings.test_size,
            random_state=settings.random_state,
        )

        logger.info(
            "Dataset loaded. Train samples: %d, Test samples: %d",
            len(X_train),
            len(X_test),
        )

        model = build_model()

        logger.info("Model initialized: %s", settings.model_name)

        model.fit(X_train, y_train)

        logger.info("Model training completed.")

        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        logger.info("Test accuracy: %.4f", accuracy)

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        settings.artifacts_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(model, settings.model_path)

        logger.info("Model saved to: %s", settings.model_path)

        return {
            "accuracy": accuracy,
            "model_path": str(settings.model_path),
        }

    except Exception:
        logger.exception("Model training failed.")
        raise


if __name__ == "__main__":
    train_and_evaluate()