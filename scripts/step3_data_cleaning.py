
from pathlib import Path

from sqlalchemy import text

from banking_ml.config import get_database_config
from banking_ml.database.connection import get_db_engine
from banking_ml.data.data_loader import load_data

from banking_ml.data.data_cleaner import clean_data
from banking_ml.data.data_validation import validate_data


def main():

    print("\nStarting Step 3: Data Cleaning and Validation")

    # 1. Load database configuration
    db_config = get_database_config()

    engine = get_db_engine()

    try:

        # 2. Test database connection
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        print("Database connection successful.")

        # 3. Load transaction data from MySQL
        df = load_data(
            engine,
            db_config["table"]
        )

        print("\nOriginal dataset shape:", df.shape)

        # 4. Perform basic cleaning
        cleaned_df = clean_data(df)

        print("\nCleaned dataset shape:", cleaned_df.shape)

        # 5. Run data validation
        print("\nRunning data validation...")

        validation_report = validate_data(cleaned_df)

        # 6. Create output directories
        output_dir = Path("data/interim")
        report_dir = Path("reports/cleaning")

        output_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

        # 7. Save validation report
        report_path = report_dir / "validation_report.csv"

        validation_report.to_csv(
            report_path,
            index=False
        )

        # 8. Display validation results
        print("\n========== VALIDATION REPORT ==========")

        print(validation_report.to_string(index=False))

        # 9. Check whether all validation checks passed
        if (
            validation_report.empty
            or "status" not in validation_report.columns
            or not validation_report["status"].eq("PASS").all()
        ):

            review_path = output_dir / "cleaned_data_for_review.csv"

            cleaned_df.to_csv(
                review_path,
                index=False
            )

            print("\nVALIDATION FAILED OR NEEDS REVIEW.")
            print("Cleaned data saved for investigation:")
            print(review_path)
            print("Validation report saved:")
            print(report_path)

            raise ValueError(
                "Data validation did not pass. "
                "Do not proceed to feature engineering yet."
            )

        # 10. Save validated data only when all checks pass
        validated_path = output_dir / "validated_data.csv"

        cleaned_df.to_csv(
            validated_path,
            index=False
        )

        # 11. Display final information
        print("\nMissing values after cleaning:")
        print(cleaned_df.isnull().sum())

        print("\nFraud label distribution:")
        print(cleaned_df["fraud_flag"].value_counts())

        print("\nFinal dataset shape:", cleaned_df.shape)

        print("\nAll validation checks passed.")
        print("Validated data saved:", validated_path)
        print("Validation report saved:", report_path)

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
