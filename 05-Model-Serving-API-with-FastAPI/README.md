
# Breast Cancer Prediction API

A machine learning model serving API built with **FastAPI** and **Scikit-learn**. This project exposes a trained Logistic Regression pipeline through HTTP endpoints and provides input validation, error handling, logging, and automated API tests.

> **Disclaimer:** This is an educational software engineering project. It is not clinically validated and must not be used for medical diagnosis or treatment decisions.

## Project Overview

This project is the fifth stage of the Real-World AI Engineering roadmap. It builds on the MLflow experiment tracking project and serves the selected trained model through a REST API.

### Main Features

- Load a serialized Scikit-learn model using Joblib.
- Serve predictions through a REST API.
- Validate request and response schemas with Pydantic.
- Provide a health-check endpoint.
- Handle validation and unexpected errors.
- Record API requests and errors using Python logging.
- Rotate log files to control their size.
- Test API behavior using Pytest and FastAPI TestClient.

## Tech Stack

- Python
- FastAPI
- Uvicorn
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Pydantic
- Pytest
- HTTPX

## Project Structure

```text
05-Model-Serving-API-with-FastAPI/
├── src/
│   └── model_serving/
│       ├── __init__.py
│       ├── logger.py
│       ├── model_loader.py
│       ├── prediction_service.py
│       └── schemas.py
├── tests/
│   └── test_api.py
├── artifacts/
│   └── model.joblib
├── logs/
│   └── api.log
├── main.py
├── pyproject.toml
├── README.md
└── .gitignore
```

## Setup

### 1. Create and activate a virtual environment

Use an existing Python virtual environment or create a new one.

### 2. Install dependencies

From the project root:

```bash
python -m pip install -e ".[dev]"
```

### 3. Prepare the model artifact

The API expects the trained model at:

```text
artifacts/model.joblib
```

The artifact is exported from Project 04 — Experiment Tracking with MLflow. The complete Scikit-learn Pipeline, including its fitted preprocessing step, should be used.

If the artifact is not available, export it from Project 04 before starting the API.

## Running the API

Start the development server:

```bash
python -m uvicorn main:
```
