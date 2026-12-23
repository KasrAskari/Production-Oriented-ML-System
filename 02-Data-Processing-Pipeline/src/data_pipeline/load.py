import pandas as pd
from pathlib import Path

from data_pipeline.config import PROCESSED_DATA_PATH


def load_data(
    dataframe: pd.DataFrame,
    output_path: Path = PROCESSED_DATA_PATH,
) -> None:
    """
    Save processed data to a CSV file.
    
    Args:
        dataframe (pd.DataFrame): _description_
        output_path (Path, optional): _description_. Defaults to PROCESSED_DATA_PATH.
    """
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
        )
    
    dataframe.to_csv(
        output_path,
        index=False
        )