# ML Training Pipeline

A modular and reproducible Machine Learning training pipeline built with Python and Scikit-learn.

This project demonstrates a structured approach to developing an end-to-end machine learning workflow, including data loading, preprocessing, model training, evaluation, and artifact persistence.

## Project Overview

The pipeline uses the **Breast Cancer Wisconsin Dataset** to build a binary classification model capable of distinguishing between malignant and benign tumors.

The project is designed with modularity, maintainability, and testability in mind.

## Workflow

1. Load the Breast Cancer Wisconsin dataset.
2. Split data into training and testing sets.
3. Scale numerical features using StandardScaler.
4. Train a Logistic Regression model.
5. Evaluate model performance.
6. Save the trained model and scaler using Joblib.
7. Log pipeline execution details.

## Project Structure

```text
03-ML-Training-Pipeline/
├── artifacts/
│   ├── model.joblib
│   └── scaler.joblib
├── logs/
│   └── pipeline.log
├── src/
│   └── ml_training_pipeline/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── model.py
│       ├── train.py
│       ├── evaluate.py
│       ├── artifacts.py
│       ├── logger.py
│       └── pipeline.py
├── tests/
│   ├── test_artifacts.py
│   ├── test_data.py
│   ├── test_evaluate.py
│   ├── test_model.py
│   ├── test_pipeline.py
│   ├── test_preprocessing.py
│   └── test_train.py
├── main.py
├── pyproject.toml
├── README.md
└── .gitignore
```

## Technologies

- Python 3.12
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Pytest
- Logging

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd 03-ML-Training-Pipeline
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Usage

Run the complete training pipeline:

```bash
python main.py
```

The pipeline automatically loads the dataset, preprocesses the data, trains the model, evaluates its performance, and saves the resulting artifacts.

## Model Performance

The model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 0.9825 |
| Precision (Malignant) | 0.9762 |
| Recall (Malignant) | 0.9762 |
| F1-score (Malignant) | 0.9762 |

Confusion Matrix:

```text
[[41  1]
 [ 1 71]]
```

These results represent a single train/test split and should not be interpreted as clinical validation.

## Testing

Run the complete test suite:

```bash
python -m pytest
```

Current test results:

```text
8 passed
```

## Key Engineering Concepts

- Modular project architecture
- Separation of concerns
- Data preprocessing and feature scaling
- Prevention of data leakage
- Model training and evaluation
- Unit and integration testing
- Logging and error handling
- Model artifact persistence

## Future Improvements

- Hyperparameter tuning
- Cross-validation
- Experiment tracking with MLflow
- Model prediction interface
- Model versioning
- API deployment with FastAPI

## License

This project is developed for educational and portfolio purposes.