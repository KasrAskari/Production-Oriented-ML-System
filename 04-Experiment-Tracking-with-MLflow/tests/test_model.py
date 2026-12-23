from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from mlflow_tracking.model import create_model


def test_create_model():
    model = create_model(C=0.5, max_iter=500)

    assert isinstance(model, Pipeline)
    assert isinstance(
        model.named_steps["classifier"],
        LogisticRegression)

    assert model.named_steps["classifier"].C == 0.5
    assert model.named_steps["classifier"].max_iter == 500


def test_model_training():
    model = create_model()

    X = [[1, 2], [2, 3], [3, 4], [4, 5]]
    y = [0, 0, 1, 1]

    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert set(predictions).issubset({0, 1})