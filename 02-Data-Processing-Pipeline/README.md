
# Data Processing Pipeline

A modular and testable data processing pipeline built with Python and Pandas.

## Overview

This project implements an ETL pipeline for processing transaction data stored in CSV files.

The pipeline extracts raw data, validates data quality, cleans invalid records, generates additional features, and saves the processed dataset.

## Architecture

```text
CSV Input
    |
    v
Extract
    |
    v
Validate
    |
    v
Transform
    |
    v
Feature Engineering
    |
    v
Load
    |
    v
Processed CSV
```

## Project Structure

```text
data-processing-pipeline/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   └── data_pipeline/
│       ├── config.py
│       ├── extract.py
│       ├── validate.py
│       ├── transform.py
│       ├── load.py
│       ├── logger.py
│       └── pipeline.py
├── tests/
├── main.py
├── pyproject.toml
└── README.md
```

## Features

- CSV data extraction
- Schema validation
- Data quality inspection
- Duplicate removal
- Missing and invalid value handling
- Date conversion
- Data normalization
- Feature engineering
- Processed CSV export
- Modular architecture
- Automated testing with Pytest
- Logging

## Installation

```bash
git clone <your-repository-url>
cd data-processing-pipeline

python -m venv .venv
```

Activate the virtual environment and install dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Usage

Place your input dataset at:

```text
data/raw/sales.csv
```

Run the pipeline:

```bash
python main.py
```

The processed dataset will be saved at:

```text
data/processed/sales_processed.csv
```

## Running Tests

```bash
python -m pytest
```

## Technologies

- Python
- Pandas
- Pytest

## License

This project is intended for educational and portfolio purposes.
