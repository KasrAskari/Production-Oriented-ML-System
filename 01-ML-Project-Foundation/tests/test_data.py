from ml_project.data import load_data


def test_load_data_shapes():
    X_train, X_test, y_train, y_test = load_data()

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    assert len(X_train) + len(X_test) == 150
    assert X_train.shape[1] == 4
    assert X_test.shape[1] == 4


def test_load_data_contains_all_classes():
    _, _, y_train, y_test = load_data()

    assert set(y_train) == {0, 1, 2}
    assert set(y_test) == {0, 1, 2}