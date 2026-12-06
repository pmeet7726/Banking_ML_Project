# We'll examine:
# 1. Fraud rates across numerical feature ranges.
# 2. Whether individual features have useful predictive information.
# 3. Whether any features are redundant.
# 4. Whether fraud cases are distributed consistently across feature ranges.
# We'll use the original training dataset, not the preprocessed data.


from pathlib import Path

import pandas as pd
from sklearn.feature_selection import mutual_info_classif


def main():

    print("\nStarting Step 9: Feature Relationship Analysis")

    # --------------------------------------------------
    # 1. Load training data
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]

    input_dir = project_root / "data/processed"

    report_dir = project_root / "reports/feature_relationships"

    report_dir.mkdir(parents=True, exist_ok=True)

    X_train = pd.read_csv(input_dir / "X_train.csv")

    y_train = pd.read_csv(input_dir / "y_train.csv")[
        "fraud_flag"
    ]

    print("Training data shape:", X_train.shape)

    # --------------------------------------------------
    # 2. Analyze fraud rates across numerical ranges
    # --------------------------------------------------

    print("\nAnalyzing numerical feature ranges...")

    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    range_results = []

    for column in numerical_columns:

        temp = pd.DataFrame({
            "feature": X_train[column],
            "fraud_flag": y_train
        })

        try:

            temp["feature_range"] = pd.qcut(
                temp["feature"],
                q=4,
                duplicates="drop"
            )

            grouped = (
                temp.groupby(
                    "feature_range",
                    observed=False
                )
                .agg(
                    customer_count=("fraud_flag", "size"),
                    fraud_cases=("fraud_flag", "sum"),
                    fraud_rate=("fraud_flag", "mean")
                )
                .reset_index()
            )

            grouped["feature_name"] = column

            grouped["fraud_rate"] *= 100

            range_results.append(grouped)

        except (ValueError, TypeError):

            print("Could not create ranges for:", column)

    if range_results:

        range_df = pd.concat(
            range_results,
            ignore_index=True
        )

        range_df.to_csv(
            report_dir / "numerical_fraud_ranges.csv",
            index=False
        )

        print("\n========== FRAUD RATE BY NUMERICAL RANGE ==========")

        print(range_df.to_string(index=False))

    # --------------------------------------------------
    # 3. Calculate mutual information
    # --------------------------------------------------

    print("\nCalculating mutual information...")

    X_numeric = X_train.select_dtypes(
        include=["number"]
    ).copy()

    # Fill missing values using training medians.
    # This is only for this exploratory analysis.

    X_numeric = X_numeric.fillna(
        X_numeric.median()
    )

    mi_scores = mutual_info_classif(
        X_numeric,
        y_train,
        discrete_features=False,
        random_state=42
    )

    mi_df = pd.DataFrame({

        "feature": X_numeric.columns,

        "mutual_information": mi_scores

    })

    mi_df = mi_df.sort_values(
        by="mutual_information",
        ascending=False
    )

    mi_df.to_csv(
        report_dir / "mutual_information_scores.csv",
        index=False
    )

    print("\n========== MUTUAL INFORMATION ==========")

    print(mi_df.to_string(index=False))

    # --------------------------------------------------
    # 4. Correlation between numerical features
    # --------------------------------------------------

    print("\nAnalyzing feature correlations...")

    correlation_matrix = X_numeric.corr()

    correlation_matrix.to_csv(
        report_dir / "feature_correlation_matrix.csv"
    )

    high_correlations = []

    for i in range(len(correlation_matrix.columns)):

        for j in range(i + 1, len(correlation_matrix.columns)):

            correlation = correlation_matrix.iloc[i, j]

            if abs(correlation) >= 0.80:

                high_correlations.append({

                    "feature_1": correlation_matrix.columns[i],

                    "feature_2": correlation_matrix.columns[j],

                    "correlation": correlation

                })

    high_corr_df = pd.DataFrame(
        high_correlations,
        columns=[
            "feature_1",
            "feature_2",
            "correlation"
        ]
    )

    high_corr_df.to_csv(
        report_dir / "high_correlations.csv",
        index=False
    )

    print("\n========== HIGH CORRELATIONS ==========")

    if high_corr_df.empty:

        print("No feature pairs with correlation >= 0.80.")

    else:

        print(high_corr_df.to_string(index=False))

    print("\nReports saved to:", report_dir)

    print("\nStep 9 completed successfully!")


if __name__ == "__main__":

    main()
