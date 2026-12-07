
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu, chi2_contingency


def calculate_cohens_d(group_0, group_1):
    """
    Calculate Cohen's d effect size.

    Positive value:
        Fraud group has a higher mean.

    Negative value:
        Fraud group has a lower mean.
    """

    std_0 = group_0.std()
    std_1 = group_1.std()

    pooled_std = np.sqrt(
        (std_0 ** 2 + std_1 ** 2) / 2
    )

    if pd.isna(pooled_std) or pooled_std == 0:
        return np.nan

    return (group_1.mean() - group_0.mean()) / pooled_std


def calculate_wilson_interval(successes, total, z=1.96):
    """
    Calculate a 95% Wilson confidence interval for a proportion.
    """

    if total == 0:
        return np.nan, np.nan

    proportion = successes / total

    denominator = 1 + (z ** 2 / total)

    centre = (
        proportion + (z ** 2 / (2 * total))
    ) / denominator

    margin = (
        z
        * np.sqrt(
            (
                proportion * (1 - proportion)
                + z ** 2 / (4 * total)
            ) / total
        )
        / denominator
    )

    return (
        max(0, centre - margin),
        min(1, centre + margin)
    )


def apply_benjamini_hochberg(p_values):
    """
    Apply Benjamini-Hochberg correction to multiple p-values.

    Returns adjusted p-values.
    """

    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p_values = p_values[valid_indices]

    sorted_order = np.argsort(valid_p_values)

    sorted_p_values = valid_p_values[sorted_order]

    total_tests = len(sorted_p_values)

    adjusted_sorted = (
        sorted_p_values
        * total_tests
        / np.arange(1, total_tests + 1)
    )

    # Enforce monotonicity from the largest p-value backwards.
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0,
        1
    )

    adjusted_valid = np.empty(total_tests)

    adjusted_valid[sorted_order] = adjusted_sorted

    adjusted[valid_indices] = adjusted_valid

    return adjusted


def main():

    print("\nStarting Step 8: Feature Signal Analysis")

    # --------------------------------------------------
    # 1. Define paths
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]

    input_dir = project_root / "data/processed"

    report_dir = project_root / "reports/feature_analysis"

    report_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Load training data
    # --------------------------------------------------

    print("\nLoading training features and target...")

    X_train = pd.read_csv(
        input_dir / "X_train.csv"
    )

    y_train = pd.read_csv(
        input_dir / "y_train.csv"
    )["fraud_flag"]

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target are not aligned."
        )

    data = X_train.copy()

    data["fraud_flag"] = y_train.values

    print("\nTraining dataset shape:", data.shape)

    print("\nTarget distribution:")

    print(
        data["fraud_flag"].value_counts().sort_index()
    )

    total_transactions = len(data)

    fraud_cases = int(data["fraud_flag"].sum())

    legitimate_cases = total_transactions - fraud_cases

    fraud_percentage = (
        fraud_cases / total_transactions
    ) * 100

    print(
        f"\nFraud transactions: {fraud_cases:,}"
    )

    print(
        f"Legitimate transactions: {legitimate_cases:,}"
    )

    print(
        f"Fraud percentage: {fraud_percentage:.2f}%"
    )

    # --------------------------------------------------
    # 3. Identify feature types
    # --------------------------------------------------

    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    # Remove identifiers if present.
    excluded_columns = [
        "customer_id",
        "transaction_id"
    ]

    numerical_columns = [
        column
        for column in numerical_columns
        if column not in excluded_columns
    ]

    categorical_columns = [
        column
        for column in categorical_columns
        if column not in excluded_columns
    ]

    print("\nNumerical features:", len(numerical_columns))

    print("Categorical features:", len(categorical_columns))

    # --------------------------------------------------
    # 4. Numerical feature analysis
    # --------------------------------------------------

    print("\nAnalyzing numerical features...")

    numeric_results = []

    for column in numerical_columns:

        legitimate = pd.to_numeric(
            data.loc[data["fraud_flag"] == 0, column],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        fraud = pd.to_numeric(
            data.loc[data["fraud_flag"] == 1, column],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        mean_0 = legitimate.mean()
        mean_1 = fraud.mean()

        median_0 = legitimate.median()
        median_1 = fraud.median()

        effect_size = calculate_cohens_d(
            legitimate,
            fraud
        )

        # Mann-Whitney U test does not require normally
        # distributed feature values.
        if len(legitimate) > 0 and len(fraud) > 0:

            try:
                test_result = mannwhitneyu(
                    legitimate,
                    fraud,
                    alternative="two-sided"
                )

                p_value = test_result.pvalue

            except ValueError:
                p_value = np.nan

        else:
            p_value = np.nan

        # For binary features, compare the percentage
        # of transactions with value 1 in each target group.
        legitimate_rate = np.nan
        fraud_rate = np.nan

        unique_values = set(
            pd.concat(
                [legitimate, fraud]
            ).unique()
        )

        is_binary = unique_values.issubset({0, 1})

        if is_binary:

            legitimate_rate = (
                legitimate.mean() * 100
            )

            fraud_rate = (
                fraud.mean() * 100
            )

        numeric_results.append({

            "feature": column,

            "legitimate_mean": mean_0,

            "fraud_mean": mean_1,

            "legitimate_median": median_0,

            "fraud_median": median_1,

            "legitimate_count": len(legitimate),

            "fraud_count": len(fraud),

            "cohens_d": effect_size,

            "absolute_effect_size": (
                abs(effect_size)
                if pd.notna(effect_size)
                else np.nan
            ),

            "legitimate_value_1_percentage": legitimate_rate,

            "fraud_value_1_percentage": fraud_rate,

            "difference_in_means": mean_1 - mean_0,

            "mann_whitney_p_value": p_value,

            "missing_values": data[column].isna().sum(),

            "is_binary": is_binary

        })

    numeric_df = pd.DataFrame(numeric_results)

    numeric_df["adjusted_p_value"] = (
        apply_benjamini_hochberg(
            numeric_df["mann_whitney_p_value"]
        )
    )

    numeric_df = numeric_df.sort_values(
        by="absolute_effect_size",
        ascending=False
    )

    numeric_df.to_csv(
        report_dir / "numeric_feature_analysis.csv",
        index=False
    )

    print("\n========== NUMERICAL FEATURE ANALYSIS ==========")

    print(
        numeric_df[
            [
                "feature",
                "legitimate_mean",
                "fraud_mean",
                "cohens_d",
                "mann_whitney_p_value",
                "adjusted_p_value"
            ]
        ].round(4).to_string(index=False)
    )

    # --------------------------------------------------
    # 5. Categorical feature analysis
    # --------------------------------------------------

    print("\nAnalyzing categorical features...")

    categorical_results = []

    categorical_tests = []

    for column in categorical_columns:

        category_analysis = (
            data.groupby(
                column,
                dropna=False
            )
            .agg(
                total_transactions=("fraud_flag", "size"),
                fraud_cases=("fraud_flag", "sum"),
                legitimate_cases=(
                    "fraud_flag",
                    lambda values: (values == 0).sum()
                ),
                fraud_rate=("fraud_flag", "mean")
            )
            .reset_index()
        )

        category_analysis.insert(
            0,
            "feature",
            column
        )

        category_analysis = category_analysis.rename(
            columns={column: "category"}
        )

        # Calculate 95% Wilson confidence intervals.
        intervals = category_analysis.apply(
            lambda row: calculate_wilson_interval(
                int(row["fraud_cases"]),
                int(row["total_transactions"])
            ),
            axis=1
        )

        category_analysis["fraud_rate_lower_95"] = [
            lower * 100
            for lower, upper in intervals
        ]

        category_analysis["fraud_rate_upper_95"] = [
            upper * 100
            for lower, upper in intervals
        ]

        category_analysis["fraud_rate"] *= 100

        # A category with fewer than 30 observations
        # should be interpreted cautiously.
        category_analysis["sample_size_warning"] = (
            category_analysis["total_transactions"] < 30
        )

        categorical_results.append(category_analysis)

        # Build a contingency table:
        # Rows = category values
        # Columns = legitimate / fraud.
        contingency = pd.crosstab(
            data[column].fillna("MISSING"),
            data["fraud_flag"]
        )

        if (
            contingency.shape[0] >= 2
            and contingency.shape[1] == 2
        ):

            try:
                chi2, p_value, degrees_of_freedom, expected = (
                    chi2_contingency(contingency)
                )

                categorical_tests.append({

                    "feature": column,

                    "chi_square": chi2,

                    "degrees_of_freedom": degrees_of_freedom,

                    "p_value": p_value,

                    "minimum_expected_count": expected.min()

                })

            except ValueError:

                categorical_tests.append({

                    "feature": column,

                    "chi_square": np.nan,

                    "degrees_of_freedom": np.nan,

                    "p_value": np.nan,

                    "minimum_expected_count": np.nan

                })

    if categorical_results:

        categorical_df = pd.concat(
            categorical_results,
            ignore_index=True
        )

        categorical_df.to_csv(
            report_dir / "categorical_feature_analysis.csv",
            index=False
        )

        print(
            "\n========== CATEGORICAL FEATURE ANALYSIS =========="
        )

        print(
            categorical_df[
                [
                    "feature",
                    "category",
                    "total_transactions",
                    "fraud_cases",
                    "fraud_rate",
                    "fraud_rate_lower_95",
                    "fraud_rate_upper_95",
                    "sample_size_warning"
                ]
            ].round(3).to_string(index=False)
        )

    # --------------------------------------------------
    # 6. Categorical statistical test results
    # --------------------------------------------------

    if categorical_tests:

        categorical_test_df = pd.DataFrame(
            categorical_tests
        )

        categorical_test_df["adjusted_p_value"] = (
            apply_benjamini_hochberg(
                categorical_test_df["p_value"]
            )
        )

        categorical_test_df.to_csv(
            report_dir / "categorical_statistical_tests.csv",
            index=False
        )

        print(
            "\n========== CATEGORICAL STATISTICAL TESTS =========="
        )

        print(
            categorical_test_df.round(4).to_string(index=False)
        )

    # --------------------------------------------------
    # 7. Missing value report
    # --------------------------------------------------

    missing_report = (
        X_train.isnull()
        .sum()
        .reset_index()
    )

    missing_report.columns = [
        "feature",
        "missing_values"
    ]

    missing_report.to_csv(
        report_dir / "missing_values.csv",
        index=False
    )

    # --------------------------------------------------
    # 8. Fraud label generation warning
    # --------------------------------------------------

    # These features were used directly or indirectly
    # when generating synthetic fraud labels.
    #
    # Their apparent relationship with fraud is therefore
    # expected and does not independently prove real-world
    # predictive power.

    synthetic_label_features = [

        "unusual_location_flag",

        "unusual_time_flag",

        "high_velocity_flag",

        "amount_deviation_ratio"

    ]

    label_analysis = pd.DataFrame({

        "feature": synthetic_label_features,

        "used_in_synthetic_label_generation": [
            True,
            True,
            True,
            True
        ]

    })

    label_analysis.to_csv(
        report_dir / "synthetic_label_rule_features.csv",
        index=False
    )

    # --------------------------------------------------
    # 9. Final summary
    # --------------------------------------------------

    print("\n========== STEP 8 SUMMARY ==========")

    print("Total training transactions:", total_transactions)

    print("Numerical features analyzed:", len(numerical_columns))

    print("Categorical features analyzed:", len(categorical_columns))

    print("Fraud transactions analyzed:", fraud_cases)

    print("Legitimate transactions analyzed:", legitimate_cases)

    print(
        "\nFeatures used in synthetic fraud label generation:"
    )

    print(synthetic_label_features)

    print("\nReports saved to:", report_dir)

    print("\nStep 8 completed successfully!")


if __name__ == "__main__":

    main()
