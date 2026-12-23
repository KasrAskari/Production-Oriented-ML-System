import sys

from mlflow_tracking.selection import (
    select_best_model,
    evaluate_best_model)

from mlflow_tracking.logger import get_logger


logger = get_logger(__name__)


def main():
    logger.info("MLflow tracking application started.")

    try:
        best_model, best_run_id = select_best_model()

        logger.info(
            "Evaluating selected model. Run ID: %s",
            best_run_id)

        metrics = evaluate_best_model(best_model)

        logger.info("Application completed successfully.")

        return metrics

    except Exception:
        logger.exception(
            "Application failed due to an unexpected error.")
        
        sys.exit(1)


if __name__ == "__main__":
    main()