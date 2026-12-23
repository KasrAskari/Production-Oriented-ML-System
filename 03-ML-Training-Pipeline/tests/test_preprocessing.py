import numpy as np

from ml_training_pipeline.data import load_dataset, split_dataset
from ml_training_pipeline.preprocessing import scale_features


def test_scale_features():
    X, y, _, _ = load_dataset()

    X_train, X_test, _, _ = split_dataset(X, y)

    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train,
        X_test,
    )

    assert X_train_scaled.shape == X_train.shape
    assert X_test_scaled.shape == X_test.shape

    assert np.allclose(X_train_scaled.mean(axis=0), 0, atol=1e-7)
    assert scaler is not None