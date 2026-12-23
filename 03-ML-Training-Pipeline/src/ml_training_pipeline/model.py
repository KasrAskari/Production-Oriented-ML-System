from sklearn.linear_model import LogisticRegression


def create_model(random_state=42):
    """
    Create and return a Logistic Regression model.
    """

    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
    )

    return model