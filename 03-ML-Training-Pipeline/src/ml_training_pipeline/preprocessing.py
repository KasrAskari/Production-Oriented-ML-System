from sklearn.preprocessing import StandardScaler


def scale_features(X_train, X_test):
    """
    Scale training and testing features using StandardScaler.

    The scaler is fitted only on training data to prevent data leakage.

    Returns:
        tuple: Scaled training data, scaled testing data, and fitted scaler.
    """

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler