
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from banking_ml.features.feature_engineering import create_features


def main():

    print("\nStarting Step 4: Feature Engineering and Data Split")

    # 1. Define project paths
    project_root = Path(__file__).resolve().parents[1]

    input_path = (
        project_root / "data/interim/validated_data.csv"
    )

    output_dir = project_root / "data/processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load validated transaction dataset
    print("\nLoading validated transaction dataset...")

    df = pd.read_csv(
        input_path,
        parse_dates=["transaction_timestamp"]
    )

    print("Original dataset shape:", df.shape)

    # 3. Create transaction-level features
    df = create_features(df)

    print("\nDataset after feature engineering:", df.shape)

    # 4. Check missing and infinite values
    print("\nMissing values in engineered dataset:")

    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0])

    numeric_df = df.select_dtypes(include="number")

    infinite_count = int(
        numeric_df.isin([float("inf"), float("-inf")])
        .sum()
        .sum()
    )

    print("\nInfinite values:", infinite_count)

    if df.isnull().any().any():
        raise ValueError(
            "Missing values found after feature engineering. "
            "Investigate before proceeding."
        )

    if infinite_count > 0:
        raise ValueError(
            "Infinite values found after feature engineering. "
            "Investigate before proceeding."
        )

    # 5. Separate target, customer IDs and transaction IDs
    y = df["fraud_flag"]

    customer_ids = df["customer_id"]
    transaction_ids = df["transaction_id"]

    # Identifiers and target must not be model input features
    X = df.drop(
        columns=[
            "fraud_flag",
            "customer_id",
            "transaction_id"
        ]
    )

    print("\nModel input feature count:", X.shape[1])

    # 6. Perform a stratified group train/test split
    # All transactions belonging to one customer stay
    # together in either training or testing.
    print("\nPerforming stratified group train/test split...")

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            y,
            groups=customer_ids
        )
    )

    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y.iloc[train_indices].copy()
    y_test = y.iloc[test_indices].copy()

    ids_train = customer_ids.iloc[train_indices].copy()
    ids_test = customer_ids.iloc[test_indices].copy()

    transaction_ids_train = (
        transaction_ids.iloc[train_indices].copy()
    )
    transaction_ids_test = (
        transaction_ids.iloc[test_indices].copy()
    )

    # 7. Verify that customers do not overlap
    train_customers = set(ids_train)
    test_customers = set(ids_test)

    customer_overlap = train_customers.intersection(
        test_customers
    )

    print("\nCustomer overlap between train and test:",
          len(customer_overlap))

    if customer_overlap:
        raise ValueError(
            "Customer overlap detected. Do not proceed."
        )

    # 8. Save engineered dataset
    df.to_csv(
        output_dir / "engineered_data.csv",
        index=False
    )

    # 9. Save training and testing features
    X_train.to_csv(
        output_dir / "X_train.csv",
        index=False
    )

    X_test.to_csv(
        output_dir / "X_test.csv",
        index=False
    )

    # 10. Save target variables
    y_train.to_frame(name="fraud_flag").to_csv(
        output_dir / "y_train.csv",
        index=False
    )

    y_test.to_frame(name="fraud_flag").to_csv(
        output_dir / "y_test.csv",
        index=False
    )

    # 11. Save customer IDs separately for traceability
    ids_train.to_frame(name="customer_id").to_csv(
        output_dir / "train_customer_ids.csv",
        index=False
    )

    ids_test.to_frame(name="customer_id").to_csv(
        output_dir / "test_customer_ids.csv",
        index=False
    )

    # 12. Save transaction IDs separately for traceability
    transaction_ids_train.to_frame(
        name="transaction_id"
    ).to_csv(
        output_dir / "train_transaction_ids.csv",
        index=False
    )

    transaction_ids_test.to_frame(
        name="transaction_id"
    ).to_csv(
        output_dir / "test_transaction_ids.csv",
        index=False
    )

    # 13. Print split results
    print("\n========== SPLIT RESULTS ==========")

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    print("y_train shape:", y_train.shape)
    print("y_test shape:", y_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    print("\nTraining fraud percentage:")
    print(round(y_train.mean() * 100, 2), "%")

    print("\nTesting fraud percentage:")
    print(round(y_test.mean() * 100, 2), "%")

    print("\nTraining customers:", ids_train.nunique())
    print("Testing customers:", ids_test.nunique())

    print("\nStep 4 completed successfully!")
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
