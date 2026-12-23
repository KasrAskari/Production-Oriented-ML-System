from ml_training_pipeline.data import load_dataset, split_dataset
from ml_training_pipeline.preprocessing import scale_features
from ml_training_pipeline.model import create_model
from ml_training_pipeline.train import train_model


def test_train_model():
    X, y, _, _ = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    X_train_scaled, X_test_scaled, _ = scale_features(
        X_train,
        X_test,
    )

    model = create_model()
    trained_model = train_model(model, X_train_scaled, y_train)

    predictions = trained_model.predict(X_test_scaled)

    assert len(predictions) == len(y_test)
    assert trained_model is model
    assert hasattr(trained_model, "coef_")