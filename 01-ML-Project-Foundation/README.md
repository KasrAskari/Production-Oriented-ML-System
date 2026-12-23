
# ML Project Foundation

A structured machine learning project for Iris flower classification.

## Features

- Modular project architecture
- Data loading and preprocessing
- Machine learning model pipeline
- Model training and evaluation
- Automated testing with pytest
- Centralized configuration management
- Logging to console and file
- Model artifact storage

## Project Structure

```text
ml-project-foundation/
├── src/
│   └── ml_project/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── logger.py
│       ├── model.py
│       └── train.py
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── artifacts/
├── logs/
├── pyproject.toml
├── README.md
└── .gitignore
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Run Tests

```bash
python -m pytest -v
```

## Train the Model

```bash
python -m ml_project.train
```

## Outputs

The trained model is saved in:

`artifacts/iris_model.joblib`

Application logs are saved in:

`logs/project.log`

## Technologies

- Python
- Scikit-learn
- Pytest
- Joblib

## Project Version

0.1.0
