import pandas as pd

from data_pipeline.load import load_data


def test_load_data(tmp_path):
    dataframe = pd.DataFrame({
        "transaction_id": [1001, 1002],
        "amount": [250.50, 120.00],
        "quantity": [2, 1],
    })

    output_path = tmp_path / "output" / "sales.csv"

    load_data(dataframe, output_path)

    assert output_path.exists()

    loaded_df = pd.read_csv(output_path)

    assert len(loaded_df) == 2
    assert list(loaded_df.columns) == list(dataframe.columns)
    pd.testing.assert_frame_equal(loaded_df, dataframe)