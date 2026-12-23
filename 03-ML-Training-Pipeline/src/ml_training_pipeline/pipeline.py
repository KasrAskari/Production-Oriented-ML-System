from ml_training_pipeline.logger import logger
from ml_training_pipeline.train import train_model
from ml_training_pipeline.model import create_model
from ml_training_pipeline.evaluate import evaluate_model
from ml_training_pipeline.artifacts import save_artifacts
from ml_training_pipeline.preprocessing import scale_features
from ml_training_pipeline.data import load_dataset, split_dataset


def run_training_pipeline():
    """
    Execute the complete machine learning training pipeline.
    """

    try:
        logger.info("Starting ML Training Pipeline.")

        # Step 1: Load dataset
        logger.info("Loading dataset...")
        X, y, feature_names, target_names = load_dataset()
        logger.info("Dataset loaded: %s samples, %s features.", *X.shape)

        # Step 2: Split dataset
        logger.info("Splitting dataset...")
        X_train, X_test, y_train, y_test = split_dataset(X, y)
        logger.info("Training samples: %s", len(X_train))
        logger.info("Testing samples: %s", len(X_test))

        # Step 3: Preprocessing
        logger.info("Scaling features...")
        X_train_scaled, X_test_scaled, scaler = scale_features(
            X_train,
            X_test,
        )

        # Step 4: Model training
        logger.info("Creating and training model...")
        model = create_model()

        trained_model = train_model(
            model,
            X_train_scaled,
            y_train,
        )

        # Step 5: Evaluation
        logger.info("Evaluating model...")
        metrics = evaluate_model(
            trained_model,
            X_test_scaled,
            y_test,
        )

        for metric_name, value in metrics.items():
            if metric_name != "confusion_matrix":
                logger.info("%s: %.4f", metric_name, value)

        logger.info("Confusion Matrix:\n%s", metrics["confusion_matrix"])

        # Step 6: Save artifacts
        logger.info("Saving model and scaler...")
        model_path, scaler_path = save_artifacts(
            trained_model,
            scaler,
        )

        logger.info("Model saved to: %s", model_path)
        logger.info("Scaler saved to: %s", scaler_path)

        logger.info("ML Training Pipeline completed successfully.")

        return trained_model, scaler, metrics

    except Exception:
        logger.exception("ML Training Pipeline failed.")
        raise