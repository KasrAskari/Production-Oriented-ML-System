import pandas as pd

from data_pipeline.validate import validate_schema


def clean_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw transaction data.

    Cleaning steps:
    1. Validate the input schema.
    2. Remove duplicate transactions.
    3. Convert numeric columns.
    4. Remove invalid amounts and quantities.
    5. Convert transaction dates.
    6. Remove invalid dates.
    7. Normalize region names.
    8. Reset the DataFrame index.
    """

    validate_schema(dataframe)

    cleaned_df = dataframe.copy()

    # Remove duplicate transactions
    cleaned_df = cleaned_df.drop_duplicates(
        subset=["transaction_id"],
        keep="first",
    )

    # Convert numeric columns
    cleaned_df["amount"] = pd.to_numeric(
        cleaned_df["amount"],
        errors="coerce",
    )

    cleaned_df["quantity"] = pd.to_numeric(
        cleaned_df["quantity"],
        errors="coerce",
    )

    # Remove missing and invalid numeric values
    cleaned_df = cleaned_df.dropna(
        subset=["amount", "quantity"]
    )

    cleaned_df = cleaned_df[
        (cleaned_df["amount"] > 0)
        & (cleaned_df["quantity"] > 0)
    ]

    # Convert transaction dates
    cleaned_df["transaction_date"] = pd.to_datetime(
        cleaned_df["transaction_date"],
        errors="coerce",
    )

    # Remove invalid dates
    cleaned_df = cleaned_df.dropna(
        subset=["transaction_date"]
    )

    # Normalize region names
    cleaned_df["region"] = cleaned_df["region"].astype("string").str.strip()

    # Remove records with missing region names
    cleaned_df = cleaned_df.dropna(subset=["region"])

    cleaned_df = cleaned_df[
        cleaned_df["region"] != ""
    ]

    # Reset index
    cleaned_df = cleaned_df.reset_index(drop=True)

    return cleaned_df


def create_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional features from cleaned transaction data.
    """

    featured_df = dataframe.copy()

    featured_df["total_amount"] = (
        featured_df["amount"] * featured_df["quantity"]
    )

    return featured_df