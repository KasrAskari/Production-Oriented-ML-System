from pathlib import Path
import joblib


MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "model.joblib")

_model = None


def load_model():
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {MODEL_PATH}")

        _model = joblib.load(MODEL_PATH)

    return _model