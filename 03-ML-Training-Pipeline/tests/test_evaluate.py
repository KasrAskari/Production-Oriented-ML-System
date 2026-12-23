from ml_training_pipeline.data import load_dataset, split_dataset
from ml_training_pipeline.preprocessing import scale_features
from ml_training_pipeline.model import create_model
from ml_training_pipeline.train import train_model
from ml_training_pipeline.evaluate import evaluate_model


def test_evaluate_model():
    X, y, _, _ = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    X_train_scaled, X_test_scaled, _ = scale_features(
        X_train,
        X_test,
    )

    model = create_model()
    trained_model = train_model(
        model,
        X_train_scaled,
        y_train,
    )

    results = evaluate_model(
        trained_model,
        X_test_scaled,
        y_test,
    )

    assert "accuracy" in results
    assert "precision" in results
    assert "recall" in results
    assert "f1_score" in results
    assert "confusion_matrix" in results

    assert 0 <= results["accuracy"] <= 1
    assert 0 <= results["precision"] <= 1
    assert 0 <= results["recall"] <= 1
    assert 0 <= results["f1_score"] <= 1

    assert results["confusion_matrix"].shape == (2, 2)