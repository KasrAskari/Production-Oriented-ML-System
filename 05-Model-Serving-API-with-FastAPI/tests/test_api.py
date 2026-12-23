import pytest

from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

import main


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def valid_features():
    dataset = load_breast_cancer(as_frame=True)
    return dataset.data.iloc[0].to_dict()


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True}


def test_prediction_success(client, valid_features):
    response = client.post(
        "/predict",
        json={"features": valid_features})

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert result["class_name"] in ["Malignant", "Benign"]

    probabilities = result["probabilities"]

    assert 0 <= probabilities["malignant"] <= 1
    assert 0 <= probabilities["benign"] <= 1

    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_prediction_with_missing_features(client):
    response = client.post(
        "/predict",
        json={
            "features": {
                "mean radius": 14.2,
            }
        }
    )

    assert response.status_code == 422
    assert response.json()["error"] == "Invalid Input"


def test_prediction_with_extra_features(client, valid_features):
    invalid_features = valid_features.copy()
    invalid_features["unknown feature"] = 10.0

    response = client.post(
        "/predict",
        json={"features": invalid_features})

    assert response.status_code == 422
    assert response.json()["error"] == "Invalid Input"


def test_prediction_with_invalid_data_type(client):
    response = client.post(
        "/predict",
        json={
            "features": {
                "mean radius": "invalid",
            }
        }
    )

    assert response.status_code == 422
    assert response.json()["error"] == "Validation Error"


def test_prediction_unexpected_error(
    client,
    valid_features,
    monkeypatch,
):
    def mock_predict(features):
        raise RuntimeError("Simulated prediction failure")

    monkeypatch.setattr(main, "predict", mock_predict)

    response = client.post(
        "/predict",
        json={"features": valid_features})

    assert response.status_code == 500
    assert response.json()["error"] == "Internal Server Error"


def test_not_found_endpoint(client):
    response = client.get("/not-found")

    assert response.status_code == 404