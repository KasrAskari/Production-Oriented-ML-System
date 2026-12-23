import pandas as pd
from pathlib import Path

from data_pipeline.config import RAW_DATA_PATH


def extract_data(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    file_path = Path(file_path)
    """
    Read raw transaction data from a CSV file.

    Args:
        file_path: Path to the input CSV file.

    Returns:
        A pandas DataFrame containing the raw data.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    dataframe = pd.read_csv(file_path)

    return dataframe