import numpy as np

from mlflow_tracking.selection import evaluate_best_model



class DummyModel:
    def predict(self, X):
        return np.array([0, 1])


def test_evaluate_best_model(monkeypatch):
    import mlflow_tracking.selection as selection

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5]
    ])

    y = np.array([0, 1, 0, 1])

    monkeypatch.setattr(
        selection,
        "load_dataset",
        lambda: (X, y))

    monkeypatch.setattr(
        selection,
        "split_dataset",
        lambda X, y: (
            X[:2],
            X[2:],
            y[:2],
            y[2:]
        )
    )

    model = DummyModel()

    metrics = evaluate_best_model(model)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0