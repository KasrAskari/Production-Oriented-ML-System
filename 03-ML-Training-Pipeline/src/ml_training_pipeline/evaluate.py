from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model using classification metrics.

    Class 0 represents malignant cases and is treated as
    the positive class for precision, recall, and F1-score.
    """

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            predictions,
            pos_label=0,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        ),
    }

    return metrics