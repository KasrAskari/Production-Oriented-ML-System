
# Experiment Tracking with MLflow

A modular Machine Learning experiment tracking project using **MLflow**, **Scikit-learn**, and **SQLite**.

The project demonstrates how to track machine learning experiments, compare hyperparameters, select the best-performing model, and evaluate a model loaded directly from MLflow without retraining.

## Project Objectives

- Build a reproducible machine learning experiment workflow.
- Track model parameters, metrics, tags, and artifacts using MLflow.
- Compare multiple experiments with different hyperparameters.
- Select the best model based on F1-score.
- Load and evaluate the selected model from MLflow.
- Implement automated tests, logging, and error handling.

## Tech Stack

- Python 3.12
- MLflow 3.18
- Scikit-learn
- NumPy
- Pandas
- SQLite
- Joblib
- Pytest

## Dataset

The project uses the **Breast Cancer Wisconsin Diagnostic Dataset**, provided by Scikit-learn.

| Property         |  Value |
| ---------------- | -----: |
| Total samples    |    569 |
| Features         |     30 |
| Training samples |    455 |
| Test samples     |    114 |
| Classification   | Binary |

The target classes are:

- `0`: Malignant
- `1`: Benign

## Project Structure

```text
04-Experiment-Tracking-with-MLflow/
│
├── src/
│   └── mlflow_tracking/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── model.py
│       ├── experiment.py
│       ├── selection.py
│       └── logger.py
│
├── tests/
│   ├── test_data.py
│   ├── test_main.py
│   ├── test_model.py
│   └── test_selection.py
│
├── artifacts/
├── logs/
├── mlruns/
├── main.py
├── pyproject.toml
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd 04-Experiment-Tracking-with-MLflow
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Running Experiments

The project uses MLflow with a local SQLite tracking database.

Tracking configuration:

```python
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "Breast-Cancer-Experiment"
```

Run the experiment workflow by calling `run_training_experiment()` from `mlflow_tracking.experiment`.

The project supports tracking:

- Model hyperparameters
- Accuracy
- Precision
- Recall
- F1-score
- Model artifacts
- Experiment tags

### Hyperparameter Comparison

The experiments compare Logistic Regression models using different values of `C`:

| Experiment   |    C | max_iter |
| ------------ | ---: | -------: |
| Experiment 1 |  0.1 |     1000 |
| Experiment 2 |  1.0 |     1000 |
| Experiment 3 | 10.0 |     1000 |

The `C` parameter controls the inverse strength of regularization.

## MLflow UI

Start the MLflow tracking interface:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

The interface allows you to inspect and compare experiments, runs, parameters, metrics, and logged models.

## Best Model Selection and Evaluation

Run the main application:

```bash
python main.py
```

The application:

1. Retrieves the configured MLflow experiment.
2. Finds the run with the highest F1-score.
3. Loads its logged model directly from MLflow.
4. Evaluates the loaded model on the test split.
5. Logs the execution process and evaluation results.

The model is loaded without retraining.

## Evaluation Results

The selected Logistic Regression model achieved the following results:

| Metric                |  Score |
| --------------------- | -----: |
| Accuracy              | 0.9825 |
| Precision (Malignant) | 0.9762 |
| Recall (Malignant)    | 0.9762 |
| F1-score (Malignant)  | 0.9762 |

Confusion Matrix:

```text
[[41  1]
 [ 1 71]]
```

These results are from a single train/test split and are intended for educational and engineering purposes, not clinical validation.

## Logging

The application uses Python's built-in logging module.

Execution logs are stored in:

```text
logs/mlflow_tracking.log
```

Logs include experiment selection, model loading, evaluation metrics, and application errors.

## Testing

Run the automated test suite:

```bash
python -m pytest
```

The tests cover:

- Dataset loading and splitting
- Model creation and training
- Best model evaluation
- Application error handling

Current test status: **6 tests passed**.

## Key Concepts Practiced

- MLflow Tracking
- Experiment Management
- Hyperparameter Comparison
- Model Selection
- Model Serialization and Loading
- SQLite Tracking Backend
- Automated Testing with Pytest
- Logging and Error Handling
- Modular Python Project Structure

## Disclaimer

This is an educational machine learning engineering project. Its results should not be interpreted as medical advice or as evidence of clinical performance.
