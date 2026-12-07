
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy import sparse

from banking_ml.preprocessing.preprocessing import build_preprocessor


def save_processed_data(data, output_path):
    """Save transformed data as NPZ if sparse, otherwise NPY."""

    if sparse.issparse(data):
        file_path = output_path.with_suffix(".npz")
        sparse.save_npz(file_path, data)
    else:
        file_path = output_path.with_suffix(".npy")
        np.save(file_path, data)

    return file_path


def check_finite_values(data, dataset_name):
    """Check transformed data for NaN and infinite values."""

    if sparse.issparse(data):
        values = data.data
    else:
        values = np.asarray(data)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{dataset_name} contains NaN or infinite values."
        )


def main():

    print("\nStarting Step 5: Data Preprocessing")

    # 1. Define project paths
    project_root = Path(__file__).resolve().parents[1]

    input_dir = project_root / "data/processed"
    output_dir = project_root / "data/preprocessed"
    model_dir = project_root / "models/preprocessing"

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load training and testing features
    print("\nLoading train and test datasets...")

    X_train = pd.read_csv(input_dir / "X_train.csv")
    X_test = pd.read_csv(input_dir / "X_test.csv")

    y_train = pd.read_csv(input_dir / "y_train.csv")
    y_test = pd.read_csv(input_dir / "y_test.csv")

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    # 3. Validate input columns and target alignment
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing feature columns do not match."
        )

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target row counts do not match."
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            "Testing features and target row counts do not match."
        )

    if y_train.shape[1] != 1 or y_test.shape[1] != 1:
        raise ValueError("Expected exactly one target column.")

    if not y_train["fraud_flag"].isin([0, 1]).all():
        raise ValueError("Training target contains invalid labels.")

    if not y_test["fraud_flag"].isin([0, 1]).all():
        raise ValueError("Testing target contains invalid labels.")

    forbidden_columns = {
        "fraud_flag",
        "customer_id",
        "transaction_id"
    }

    unexpected_columns = forbidden_columns.intersection(
        X_train.columns
    )

    if unexpected_columns:
        raise ValueError(
            f"Target or identifier columns found in X: "
            f"{sorted(unexpected_columns)}"
        )

    # 4. Build preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    # 5. Fit ONLY on training data
    print("\nFitting preprocessor on training data...")

    X_train_processed = preprocessor.fit_transform(X_train)

    # 6. Transform testing data using fitted preprocessor
    print("\nTransforming test data...")

    X_test_processed = preprocessor.transform(X_test)

    # 7. Validate transformed datasets
    if X_train_processed.shape[1] != X_test_processed.shape[1]:
        raise ValueError(
            "Training and testing transformed feature counts differ."
        )

    check_finite_values(
        X_train_processed,
        "Training data"
    )

    check_finite_values(
        X_test_processed,
        "Testing data"
    )

    # 8. Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    feature_names_df = pd.DataFrame({
        "feature_name": feature_names
    })

    feature_names_df.to_csv(
        output_dir / "feature_names.csv",
        index=False
    )

    # 9. Save transformed features
    train_path = save_processed_data(
        X_train_processed,
        output_dir / "X_train_processed"
    )

    test_path = save_processed_data(
        X_test_processed,
        output_dir / "X_test_processed"
    )

    # 10. Save target variables
    y_train.to_csv(
        output_dir / "y_train.csv",
        index=False
    )

    y_test.to_csv(
        output_dir / "y_test.csv",
        index=False
    )

    # 11. Save IDs for transaction traceability
    for filename in [
        "train_customer_ids.csv",
        "test_customer_ids.csv",
        "train_transaction_ids.csv",
        "test_transaction_ids.csv"
    ]:
        source_path = input_dir / filename

        if not source_path.exists():
            raise FileNotFoundError(
                f"Expected traceability file not found: {source_path}"
            )

        pd.read_csv(source_path).to_csv(
            output_dir / filename,
            index=False
        )

    # 12. Save fitted preprocessing pipeline
    preprocessor_path = model_dir / "preprocessor.joblib"

    joblib.dump(
        preprocessor,
        preprocessor_path
    )

    # 13. Print results
    print("\n========== PREPROCESSING RESULTS ==========")

    print("Processed training shape:", X_train_processed.shape)
    print("Processed testing shape:", X_test_processed.shape)

    print("Number of transformed features:", len(feature_names))

    print("Training output file:", train_path)
    print("Testing output file:", test_path)

    print("Saved feature names:", output_dir / "feature_names.csv")
    print("Saved preprocessor:", preprocessor_path)

    print("\nTraining target rows:", len(y_train))
    print("Testing target rows:", len(y_test))

    print("\nAll preprocessing checks passed.")
    print("\nStep 5 completed successfully!")


if __name__ == "__main__":
    main()
