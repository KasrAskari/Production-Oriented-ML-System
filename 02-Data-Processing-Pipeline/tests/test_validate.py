import pandas as pd
import pytest

from data_pipeline.validate import (
    validate_schema,
    inspect_data_quality,
)


def test_validate_schema():
    dataframe = pd.DataFrame({
        "transaction_id": [1001],
        "customer_id": ["C001"],
        "amount": [250.50],
        "quantity": [2],
        "transaction_date": ["2026-01-10"],
        "region": ["North"],
    })

    validate_schema(dataframe)


def test_validate_schema_missing_column():
    dataframe = pd.DataFrame({
        "transaction_id": [1001],
        "customer_id": ["C001"],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(dataframe)


def test_inspect_data_quality():
    dataframe = pd.DataFrame({
        "transaction_id": [1001, 1002, 1002],
        "customer_id": ["C001", "C002", "C002"],
        "amount": [250.50, None, -50.00],
        "quantity": [2, 0, 1],
        "transaction_date": [
            "2026-01-10",
            "not-a-date",
            "2026-01-18",
        ],
        "region": ["North", " East", "South"],
    })

    report = inspect_data_quality(dataframe)

    assert report["missing_values"] == 1
    assert report["duplicate_transactions"] == 1
    assert report["invalid_amounts"] == 2
    assert report["invalid_quantities"] == 1
    assert report["invalid_dates"] == 1
    assert report["regions_with_whitespace"] == 1