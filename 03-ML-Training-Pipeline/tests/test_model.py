from sklearn.linear_model import LogisticRegression

from ml_training_pipeline.model import create_model


def test_create_model():
    model = create_model()

    assert isinstance(model, LogisticRegression)
    assert model.max_iter == 1000