from pathlib import Path
import joblib

from mlflow_tracking.selection import select_best_model


def export_model():
    print("Loading the best model from MLflow...")

    model, run_id = select_best_model()

    output_path = (
        Path("..")
        / "05-Model-Serving-API-with-FastAPI"
        / "artifacts"
        / "model.joblib")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_path)

    print("\nModel exported successfully!")
    print(f"Run ID: {run_id}")
    print(f"Model path: {output_path.resolve()}")


if __name__ == "__main__":
    export_model()