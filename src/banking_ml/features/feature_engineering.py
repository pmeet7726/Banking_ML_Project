
import numpy as np
import pandas as pd


def create_features(df):
    """
    Create transaction-level features for banking fraud detection.

    The fraud_flag is retained as the target.
    Identifier columns are retained for traceability but
    will not be used as model input features.
    """

    df = df.copy()

    print("\nStarting transaction feature engineering...")

    # 1. Convert transaction timestamp to datetime
    df["transaction_timestamp"] = pd.to_datetime(
        df["transaction_timestamp"],
        errors="coerce"
    )

    # 2. Extract the transaction hour (0-23)
    df["transaction_hour"] = (
        df["transaction_timestamp"].dt.hour
    )

    # 3. Extract the day of the week
    # Monday = 0, Sunday = 6
    df["transaction_day_of_week"] = (
        df["transaction_timestamp"].dt.dayofweek
    )

    # 4. Identify weekend transactions
    df["is_weekend"] = (
        df["transaction_day_of_week"] >= 5
    ).astype("int8")

    # 5. Extract the transaction month
    df["transaction_month"] = (
        df["transaction_timestamp"].dt.month
    )

    # 6. Reduce the skew in transaction amounts
    # log1p(x) calculates log(1 + x)
    df["log_transaction_amount"] = np.log1p(
        df["transaction_amount"]
    )

    # 7. Remove the original timestamp after extracting
    # the useful time-based information
    df = df.drop(
        columns=["transaction_timestamp"]
    )

    print("Transaction feature engineering completed.")

    return df
