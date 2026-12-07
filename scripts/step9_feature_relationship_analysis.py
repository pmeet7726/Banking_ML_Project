
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder


def main():

    print("\nStarting Step 9: Feature Relationship Analysis")

    # --------------------------------------------------
    # 1. Define paths
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]

    input_dir = project_root / "data/processed"

    report_dir = (
        project_root / "reports/feature_relationships"
    )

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

    if y_train.nunique() != 2:
        raise ValueError(
            "Expected a binary fraud target."
        )

    print("Training data shape:", X_train.shape)

    print("\nTarget distribution:")
    print(y_train.value_counts())

    print(
        "\nFraud percentage:",
        round(y_train.mean() * 100, 2),
        "%"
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

    print("\nNumerical features:", len(numerical_columns))
    print("Categorical features:", len(categorical_columns))

    # --------------------------------------------------
    # 4. Analyze fraud rates across numerical ranges
    # --------------------------------------------------

    print("\nAnalyzing numerical feature ranges...")

    range_results = []

    for column in numerical_columns:

        temp = pd.DataFrame({
            "feature_value": X_train[column],
            "fraud_flag": y_train
        })

        try:

            temp["feature_range"] = pd.qcut(
                temp["feature_value"],
                q=4,
                duplicates="drop"
            )

            grouped = (
                temp.groupby(
                    "feature_range",
                    observed=True
                )
                .agg(
                    transaction_count=("fraud_flag", "size"),
                    fraud_cases=("fraud_flag", "sum"),
                    fraud_rate=("fraud_flag", "mean")
                )
                .reset_index()
            )

            grouped["feature"] = column

            grouped["fraud_rate"] *= 100

            range_results.append(grouped)

        except (ValueError, TypeError) as error:

            print(
                f"Could not create ranges for {column}: {error}"
            )

    if range_results:

        range_df = pd.concat(
            range_results,
            ignore_index=True
        )

        range_df = range_df[
            [
                "feature",
                "feature_range",
                "transaction_count",
                "fraud_cases",
                "fraud_rate"
            ]
        ]

        range_df.to_csv(
            report_dir / "numerical_fraud_ranges.csv",
            index=False
        )

        print(
            "\n========== FRAUD RATE BY NUMERICAL RANGE =========="
        )

        print(
            range_df.round(3).to_string(index=False)
        )

    # --------------------------------------------------
    # 5. Analyze categorical fraud rates
    # --------------------------------------------------

    print("\nAnalyzing categorical feature relationships...")

    categorical_results = []

    for column in categorical_columns:

        grouped = (
            pd.DataFrame({
                "category": X_train[column].fillna(
                    "Missing"
                ).astype(str),
                "fraud_flag": y_train
            })
            .groupby("category")
            .agg(
                transaction_count=("fraud_flag", "size"),
                fraud_cases=("fraud_flag", "sum"),
                fraud_rate=("fraud_flag", "mean")
            )
            .reset_index()
        )

        grouped["feature"] = column

        grouped["fraud_rate"] *= 100

        categorical_results.append(grouped)

    if categorical_results:

        categorical_df = pd.concat(
            categorical_results,
            ignore_index=True
        )

        categorical_df = categorical_df[
            [
                "feature",
                "category",
                "transaction_count",
                "fraud_cases",
                "fraud_rate"
            ]
        ]

        categorical_df.to_csv(
            report_dir / "categorical_fraud_rates.csv",
            index=False
        )

        print(
            "\n========== CATEGORICAL FRAUD RATES =========="
        )

        print(
            categorical_df.round(3).to_string(index=False)
        )

    # --------------------------------------------------
    # 6. Calculate mutual information
    # --------------------------------------------------

    print("\nCalculating mutual information...")

    # Numerical feature preparation.
    X_numeric = X_train[
        numerical_columns
    ].copy()

    X_numeric = X_numeric.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_numeric = X_numeric.fillna(
        X_numeric.median()
    )

    # Categorical feature preparation.
    X_categorical = X_train[
        categorical_columns
    ].copy()

    for column in categorical_columns:

        X_categorical[column] = (
            X_categorical[column]
            .fillna("Missing")
            .astype(str)
        )

    if categorical_columns:

        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

        X_categorical_encoded = encoder.fit_transform(
            X_categorical
        )

        X_categorical_encoded = pd.DataFrame(
            X_categorical_encoded,
            columns=categorical_columns,
            index=X_train.index
        )

    else:

        X_categorical_encoded = pd.DataFrame(
            index=X_train.index
        )

    # Combine both types of features.
    X_mi = pd.concat(
        [
            X_numeric,
            X_categorical_encoded
        ],
        axis=1
    )

    discrete_features = [
        False
    ] * len(numerical_columns) + [
        True
    ] * len(categorical_columns)

    mi_scores = mutual_info_classif(
        X_mi,
        y_train,
        discrete_features=discrete_features,
        random_state=42
    )

    mi_df = pd.DataFrame({

        "feature": X_mi.columns,

        "feature_type": [
            "numerical"
        ] * len(numerical_columns) + [
            "categorical"
        ] * len(categorical_columns),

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

    print(
        mi_df.round(5).to_string(index=False)
    )

    # --------------------------------------------------
    # 7. Analyze numerical feature correlations
    # --------------------------------------------------

    print("\nAnalyzing numerical feature correlations...")

    correlation_matrix = X_numeric.corr(
        method="pearson"
    )

    correlation_matrix.to_csv(
        report_dir / "feature_correlation_matrix.csv"
    )

    high_correlations = []

    for i in range(len(correlation_matrix.columns)):

        for j in range(
            i + 1,
            len(correlation_matrix.columns)
        ):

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

        print(
            "No numerical feature pairs with "
            "absolute correlation >= 0.80."
        )

    else:

        print(
            high_corr_df.round(4).to_string(index=False)
        )

    # --------------------------------------------------
    # 8. Identify synthetic label-generation features
    # --------------------------------------------------

    print(
        "\nAnalyzing synthetic label-generation dependencies..."
    )

    label_generation_features = [
        "unusual_location_flag",
        "unusual_time_flag",
        "high_velocity_flag",
        "amount_deviation_ratio"
    ]

    dependency_results = []

    for column in label_generation_features:

        if column in X_train.columns:

            dependency_results.append({

                "feature": column,

                "used_in_synthetic_label_generation": True,

                "present_in_model_inputs": True

            })

    dependency_df = pd.DataFrame(
        dependency_results
    )

    dependency_df.to_csv(
        report_dir / "synthetic_label_dependencies.csv",
        index=False
    )

    print(
        "\nFeatures used in synthetic label generation:"
    )

    print(
        dependency_df.to_string(index=False)
    )

    # --------------------------------------------------
    # 9. Save analysis summary
    # --------------------------------------------------

    summary = {

        "training_transactions": int(len(X_train)),

        "fraud_transactions": int(y_train.sum()),

        "legitimate_transactions": int(
            (y_train == 0).sum()
        ),

        "fraud_percentage": round(
            float(y_train.mean() * 100), 4
        ),

        "numerical_features": len(numerical_columns),

        "categorical_features": len(categorical_columns),

        "mutual_information_features": len(mi_df),

        "high_correlation_pairs": len(high_corr_df),

        "synthetic_label_generation_features": (
            dependency_df["feature"].tolist()
        )

    }

    summary_path = (
        report_dir / "feature_relationship_summary.json"
    )

    import json

    with open(summary_path, "w") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== STEP 9 SUMMARY ==========")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nReports saved to:", report_dir)

    print("\nStep 9 completed successfully!")


if __name__ == "__main__":

    main()
