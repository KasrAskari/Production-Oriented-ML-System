from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_dataset():
    """
    Load the Breast Cancer Wisconsin dataset.

    Returns:
        tuple: Features, target, feature names, and target names.
    """

    dataset = load_breast_cancer(as_frame=True)

    X = dataset.data
    y = dataset.target

    feature_names = dataset.feature_names
    target_names = dataset.target_names

    return X, y, feature_names, target_names


def split_dataset(X, y, test_size=0.2, random_state=42):
    """
    Split the dataset into training and testing sets.
    """

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )