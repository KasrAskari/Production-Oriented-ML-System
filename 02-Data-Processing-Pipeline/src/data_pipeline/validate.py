import pandas as pd


REQUIRED_COLUMNS = [
    "transaction_id",
    "customer_id",
    "amount",
    "quantity",
    "transaction_date",
    "region",
]


def validate_schema(dataframe: pd.DataFrame) -> None:
    """
    Validate the structure of the input DataFrame.

    Raises:
        ValueError: If required columns are missing or the DataFrame is empty.
    """
    if dataframe.empty:
        raise ValueError("The input dataset is empty.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def inspect_data_quality(dataframe: pd.DataFrame) -> dict:
    """
    Inspect data quality issues without modifying the original DataFrame.

    Returns:
        A dictionary containing the number of detected issues.
    """
    validate_schema(dataframe)

    amount = pd.to_numeric(dataframe["amount"], errors="coerce")
    quantity = pd.to_numeric(dataframe["quantity"], errors="coerce")

    transaction_dates = pd.to_datetime(
        dataframe["transaction_date"],
        errors="coerce",
    )

    quality_report = {
        "missing_values": int(dataframe.isnull().sum().sum()),

        "duplicate_transactions": int(
            dataframe["transaction_id"].duplicated().sum()
        ),

        "invalid_amounts": int(
            (amount.isna() | (amount <= 0)).sum()
        ),

        "invalid_quantities": int(
            (quantity.isna() | (quantity <= 0)).sum()
        ),

        "invalid_dates": int(transaction_dates.isna().sum()),

        "regions_with_whitespace": int(
            (
                dataframe["region"].notna()
                & dataframe["region"].ne(
                    dataframe["region"].astype("string").str.strip())).sum())
    }

    return quality_report