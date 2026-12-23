import pandas as pd

from data_pipeline.transform import clean_data, create_features


def create_sample_data():
    return pd.DataFrame({
        "transaction_id": [1001, 1002, 1002, 1003, 1004],
        "customer_id": ["C001", "C002", "C002", "C003", "C004"],
        "amount": [250.50, 120.00, 120.00, None, -50.00],
        "quantity": [2, 1, 1, 2, 1],
        "transaction_date": [
            "2026-01-10",
            "2026-01-11",
            "2026-01-11",
            "2026-01-12",
            "2026-01-13",
        ],
        "region": ["North", "South", "South", "East", "West"],
    })


def test_clean_data_removes_invalid_records():
    dataframe = create_sample_data()

    cleaned_df = clean_data(dataframe)

    assert len(cleaned_df) == 2
    assert cleaned_df["transaction_id"].is_unique
    assert cleaned_df["amount"].gt(0).all()
    assert cleaned_df["quantity"].gt(0).all()
    assert cleaned_df["transaction_date"].notna().all()


def test_clean_data_does_not_modify_original():
    dataframe = create_sample_data()
    original_df = dataframe.copy(deep=True)

    clean_data(dataframe)

    pd.testing.assert_frame_equal(dataframe, original_df)


def test_create_features():
    dataframe = pd.DataFrame({
        "amount": [100.0, 250.0],
        "quantity": [2, 3],
    })

    featured_df = create_features(dataframe)

    assert "total_amount" in featured_df.columns
    assert featured_df["total_amount"].tolist() == [200.0, 750.0]