import joblib

from ml_training_pipeline.config import (
    ARTIFACTS_DIR,
    MODEL_PATH,
    SCALER_PATH,
)


def save_artifacts(
    model,
    scaler,
    model_path=MODEL_PATH,
    scaler_path=SCALER_PATH,
):
    """
    Save the trained model and fitted scaler.
    """

    model_path.parent.mkdir(parents=True, exist_ok=True)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    return model_path, scaler_path