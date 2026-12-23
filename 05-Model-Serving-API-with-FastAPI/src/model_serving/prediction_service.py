import pandas as pd
from sklearn.datasets import load_breast_cancer

from model_serving.model_loader import load_model


# Load the original feature names from Scikit-learn.
FEATURE_NAMES = load_breast_cancer().feature_names.tolist()


def predict(features: dict[str, float]) -> dict:
    model = load_model()

    # Validate the received feature names.
    expected_features = set(FEATURE_NAMES)
    received_features = set(features.keys())

    missing_features = expected_features - received_features
    extra_features = received_features - expected_features

    if missing_features or extra_features:
        raise ValueError(
            f"Invalid features. "
            f"Missing: {sorted(missing_features)}. "
            f"Extra: {sorted(extra_features)}.")

    # Preserve the exact feature order used during training.
    input_data = pd.DataFrame(
        [[features[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES)

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    class_names = {
        0: "Malignant",
        1: "Benign"}

    return {
        "prediction": prediction,
        "class_name": class_names[prediction],
        "probabilities": {
            "malignant": float(probabilities[0]),
            "benign": float(probabilities[1])}
    }