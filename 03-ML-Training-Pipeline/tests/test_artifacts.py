import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml_training_pipeline.artifacts import save_artifacts


def test_save_artifacts(tmp_path):
    model = LogisticRegression()
    scaler = StandardScaler()

    model_path = tmp_path / "artifacts" / "model.joblib"
    scaler_path = tmp_path / "artifacts" / "scaler.joblib"

    saved_model_path, saved_scaler_path = save_artifacts(
        model,
        scaler,
        model_path,
        scaler_path,
    )

    assert saved_model_path.exists()
    assert saved_scaler_path.exists()

    loaded_model = joblib.load(saved_model_path)
    loaded_scaler = joblib.load(saved_scaler_path)

    assert isinstance(loaded_model, LogisticRegression)
    assert isinstance(loaded_scaler, StandardScaler)