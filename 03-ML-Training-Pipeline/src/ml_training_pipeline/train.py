def train_model(model, X_train, y_train):
    """
    Train the model using the training dataset.

    Returns:
        The trained model.
    """

    model.fit(X_train, y_train)

    return model