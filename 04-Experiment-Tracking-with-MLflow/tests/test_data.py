from mlflow_tracking.data import load_dataset, split_dataset


def test_load_dataset():
    X, y = load_dataset()

    assert X.shape == (569, 30)
    assert len(y) == 569
    assert X.shape[0] == len(y)


def test_split_dataset():
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    assert len(X_train) == 455
    assert len(X_test) == 114
    assert len(y_train) == 455
    assert len(y_test) == 114