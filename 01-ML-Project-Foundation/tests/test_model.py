from sklearn.pipeline import Pipeline

from ml_project.data import load_data
from ml_project.model import build_model


def test_build_model_returns_pipeline():
    model = build_model()

    assert isinstance(model, Pipeline)


def test_model_can_fit_and_predict():
    X_train, X_test, y_train, _ = load_data()

    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({0, 1, 2})