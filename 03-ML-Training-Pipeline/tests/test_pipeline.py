import numpy as np

from ml_training_pipeline.pipeline import run_training_pipeline


def test_run_training_pipeline():
    model, scaler, metrics = run_training_pipeline()

    assert hasattr(model, "coef_")
    assert scaler is not None

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics

    assert metrics["confusion_matrix"].shape == (2, 2)

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1_score"] <= 1