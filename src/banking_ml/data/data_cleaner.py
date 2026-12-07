
"""Utilities for cleaning transaction-level banking data."""

import pandas as pd


def clean_data(df):
    """
    Perform basic cleaning on transaction-level banking data.

    Important:
    - Does not perform missing-value imputation.
    - Does not remove outliers.
    - Does not remove transactions based on assumptions.
    - Does not remove repeated customer IDs.
    - Does not modify fraud labels.
    """

    df = df.copy()

    print("\nStarting transaction data cleaning...")

    # 1. Remove exact duplicate records
    duplicates_before = df.duplicated().sum()

    df = df.drop_duplicates().copy()

    print(f"Exact duplicate records removed: {duplicates_before}")

    # 2. Standardize categorical columns
    categorical_columns = [
        "merchant_category",
        "transaction_location",
        "payment_channel"
    ]

    for column in categorical_columns:
        if column in df.columns:
            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .replace("", pd.NA)
            )

    # 3. Convert numeric columns
    numeric_columns = [
        "transaction_id",
        "customer_id",
        "transaction_amount",
        "transactions_last_hour",
        "avg_customer_transaction_amount",
        "amount_deviation_ratio",
        "unusual_location_flag",
        "unusual_time_flag",
        "high_velocity_flag",
        "fraud_flag"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # 4. Convert transaction timestamp
    if "transaction_timestamp" in df.columns:
        df["transaction_timestamp"] = pd.to_datetime(
            df["transaction_timestamp"],
            errors="coerce"
        )

    print("Transaction data cleaning completed.")

    return df
