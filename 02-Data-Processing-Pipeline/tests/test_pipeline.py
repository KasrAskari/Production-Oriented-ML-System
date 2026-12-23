import pandas as pd

from data_pipeline import pipeline


def test_run_pipeline(monkeypatch):
    sample_df = pd.DataFrame({
        "transaction_id": [1001, 1002, 1003],
        "customer_id": ["C001", "C002", "C003"],
        "amount": [100.0, 200.0, 300.0],
        "quantity": [2, 1, 3],
        "transaction_date": [
            "2026-01-10",
            "2026-01-11",
            "2026-01-12",
        ],
        "region": ["North", "South", "East"],
    })

    saved_data = {}

    def mock_extract_data():
        return sample_df.copy()

    def mock_load_data(dataframe):
        saved_data["dataframe"] = dataframe.copy()

    monkeypatch.setattr(
        pipeline,
        "extract_data",
        mock_extract_data,
    )

    monkeypatch.setattr(
        pipeline,
        "load_data",
        mock_load_data,
    )

    result = pipeline.run_pipeline()

    assert len(result) == 3
    assert "total_amount" in result.columns
    assert "dataframe" in saved_data

    pd.testing.assert_frame_equal(
        result,
        saved_data["dataframe"],
    )