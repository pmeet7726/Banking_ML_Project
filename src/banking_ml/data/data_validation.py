
import numpy as np
import pandas as pd


def validate_data(df):

    validation_results = []

    def add_result(check_name, column, invalid_count, description):

        validation_results.append({
            "check": check_name,
            "column": column,
            "invalid_count": int(invalid_count),
            "description": description,
            "status": "PASS" if invalid_count == 0 else "REVIEW"
        })

    # -------------------------------------------------
    # 1. Check required columns
    # -------------------------------------------------

    required_columns = [
        "transaction_id",
        "customer_id",
        "transaction_timestamp",
        "transaction_amount",
        "merchant_category",
        "transaction_location",
        "payment_channel",
        "transactions_last_hour",
        "avg_customer_transaction_amount",
        "amount_deviation_ratio",
        "unusual_location_flag",
        "unusual_time_flag",
        "high_velocity_flag",
        "fraud_flag"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    add_result(
        "Missing required columns",
        "dataset",
        len(missing_columns),
        f"Missing columns: {missing_columns}"
    )

    # Stop further checks if required columns are missing
    if missing_columns:
        return pd.DataFrame(validation_results)

    # -------------------------------------------------
    # 2. Check duplicate transaction IDs
    # -------------------------------------------------

    duplicate_ids = df["transaction_id"].duplicated().sum()

    add_result(
        "Duplicate transaction IDs",
        "transaction_id",
        duplicate_ids,
        "Every transaction must have a unique transaction ID."
    )

    # -------------------------------------------------
    # 3. Check duplicate complete records
    # -------------------------------------------------

    duplicate_records = df.duplicated().sum()

    add_result(
        "Duplicate transaction records",
        "all columns",
        duplicate_records,
        "Check whether complete transaction records are duplicated."
    )

    # -------------------------------------------------
    # 4. Check missing values
    # -------------------------------------------------

    missing_values = df[required_columns].isna().sum()

    for column, count in missing_values.items():

        add_result(
            "Missing values",
            column,
            count,
            "Required transaction fields should not be missing."
        )

    # -------------------------------------------------
    # 5. Check fraud target values
    # -------------------------------------------------

    invalid_target = (
        ~df["fraud_flag"].isin([0, 1])
    ).sum()

    add_result(
        "Invalid target values",
        "fraud_flag",
        invalid_target,
        "Fraud target must contain only 0 or 1."
    )

    # -------------------------------------------------
    # 6. Check positive transaction amounts
    # -------------------------------------------------

    invalid_amounts = (
        df["transaction_amount"].notna()
        & (
            ~np.isfinite(df["transaction_amount"])
            | (df["transaction_amount"] <= 0)
        )
    ).sum()

    add_result(
        "Invalid transaction amounts",
        "transaction_amount",
        invalid_amounts,
        "Transaction amounts must be finite and greater than zero."
    )

    # -------------------------------------------------
    # 7. Check customer IDs
    # -------------------------------------------------

    invalid_customer_ids = (
        df["customer_id"].notna()
        & (df["customer_id"] <= 0)
    ).sum()

    add_result(
        "Invalid customer IDs",
        "customer_id",
        invalid_customer_ids,
        "Customer IDs must be positive."
    )

    # -------------------------------------------------
    # 8. Check transaction timestamps
    # -------------------------------------------------

    parsed_dates = pd.to_datetime(
        df["transaction_timestamp"],
        errors="coerce"
    )

    invalid_dates = parsed_dates.isna().sum()

    add_result(
        "Invalid transaction timestamps",
        "transaction_timestamp",
        invalid_dates,
        "Transaction timestamps must be valid dates."
    )

    # -------------------------------------------------
    # 9. Check non-negative transaction features
    # -------------------------------------------------

    non_negative_columns = [
        "transactions_last_hour",
        "avg_customer_transaction_amount",
        "amount_deviation_ratio"
    ]

    for column in non_negative_columns:

        invalid_count = (
            df[column].notna()
            & (
                ~np.isfinite(df[column])
                | (df[column] < 0)
            )
        ).sum()

        add_result(
            "Invalid negative or non-finite values",
            column,
            invalid_count,
            "Expected finite, non-negative values."
        )

    # -------------------------------------------------
    # 10. Check binary flags
    # -------------------------------------------------

    binary_columns = [
        "unusual_location_flag",
        "unusual_time_flag",
        "high_velocity_flag"
    ]

    for column in binary_columns:

        invalid_count = (
            ~df[column].isin([0, 1])
        ).sum()

        add_result(
            "Invalid binary flags",
            column,
            invalid_count,
            "Flag columns must contain only 0 or 1."
        )

    # -------------------------------------------------
    # 11. Check high velocity flag consistency
    # -------------------------------------------------

    valid_velocity_rows = (
        df["transactions_last_hour"].notna()
        & df["high_velocity_flag"].isin([0, 1])
    )

    expected_velocity_flag = (
        df["transactions_last_hour"] >= 8
    )

    invalid_velocity_flags = (
        valid_velocity_rows
        & (
            df["high_velocity_flag"]
            != expected_velocity_flag.astype(int)
        )
    ).sum()

    add_result(
        "High velocity flag consistency",
        "high_velocity_flag",
        invalid_velocity_flags,
        "High velocity should be 1 when transactions_last_hour is 8 or more."
    )

    # -------------------------------------------------
    # 12. Check unusual time flag consistency
    # -------------------------------------------------

    valid_timestamp_rows = (
        parsed_dates.notna()
        & df["unusual_time_flag"].isin([0, 1])
    )

    expected_time_flag = (
        parsed_dates.dt.hour.between(0, 5)
    )

    invalid_time_flags = (
        valid_timestamp_rows
        & (
            df["unusual_time_flag"]
            != expected_time_flag.astype(int)
        )
    ).sum()

    add_result(
        "Unusual time flag consistency",
        "unusual_time_flag",
        invalid_time_flags,
        "Unusual time should be 1 for transactions between 00:00 and 05:59."
    )

    # -------------------------------------------------
    # 13. Check amount deviation ratio consistency
    # -------------------------------------------------

    valid_ratio_rows = (
        df["transaction_amount"].notna()
        & df["avg_customer_transaction_amount"].notna()
        & df["amount_deviation_ratio"].notna()
        & (df["avg_customer_transaction_amount"] > 0)
    )

    expected_ratio = (
        df.loc[valid_ratio_rows, "transaction_amount"]
        / df.loc[
            valid_ratio_rows,
            "avg_customer_transaction_amount"
        ]
    )

    actual_ratio = df.loc[
        valid_ratio_rows,
        "amount_deviation_ratio"
    ]

    invalid_ratios = (
        (expected_ratio - actual_ratio).abs() > 0.02
    ).sum()

    add_result(
        "Amount deviation ratio consistency",
        "amount_deviation_ratio",
        invalid_ratios,
        "Ratio should approximately equal transaction amount divided by average amount."
    )

    # -------------------------------------------------
    # 14. Generate validation report
    # -------------------------------------------------

    validation_report = pd.DataFrame(
        validation_results
    )

    return validation_report
