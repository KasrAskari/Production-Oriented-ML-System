import pandas as pd
import pytest

from data_pipeline.extract import extract_data


def test_extract_data():
    dataframe = extract_data()
    
    assert isinstance(dataframe, pd.DataFrame)
    assert not dataframe.empty
    assert "transaction_id" in dataframe.columns
    
    
def test_extract_data_file_not_found():
    with pytest.raises(FileNotFoundError):
        extract_data(file_path="non_existent_file.csv")