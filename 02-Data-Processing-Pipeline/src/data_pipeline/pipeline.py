from data_pipeline.logger import logger
from data_pipeline.load import load_data
from data_pipeline.extract import extract_data
from data_pipeline.validate import inspect_data_quality
from data_pipeline.transform import clean_data, create_features


def run_pipeline():
    """
    Execute the complete data processing pipeline.

    Steps:
        1. Extract raw data.
        2. Inspect data quality.
        3. Clean invalid records.
        4. Create additional features.
        5. Save processed data.
    """

    try:
        logger.info("Starting data processing pipeline.")

        # Step 1: Extract
        logger.info("[1/5] Extracting raw data...")

        raw_df = extract_data()

        logger.info("Raw dataset shape: %s", raw_df.shape)

        # Step 2: Validate
        logger.info("[2/5] Inspecting data quality...")

        quality_report = inspect_data_quality(raw_df)

        for issue, count in quality_report.items():
            logger.info("%s: %s", issue, count)

        # Step 3: Clean
        logger.info("[3/5] Cleaning data...")

        cleaned_df = clean_data(raw_df)

        logger.info("Cleaned dataset shape: %s", cleaned_df.shape)

        # Step 4: Feature Engineering
        logger.info("[4/5] Creating features...")

        featured_df = create_features(cleaned_df)

        logger.info("Final dataset shape: %s", featured_df.shape)

        # Step 5: Load
        logger.info("[5/5] Loading processed data...")

        load_data(featured_df)

        logger.info("Processed data saved successfully.")
        logger.info("Data processing pipeline completed successfully.")

        return featured_df

    except Exception:
        logger.exception("Data processing pipeline failed.")
        raise
