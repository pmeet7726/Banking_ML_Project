
from pathlib import Path

import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)

from banking_ml.models.train_models import get_models
from banking_ml.preprocessing.preprocessing import build_preprocessor


def main():

    print("\nStarting Step 10: Feature Ablation Analysis")

    # --------------------------------------------------
    # 1. Define project paths
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]

    input_dir = project_root / "data/processed"
    trace_dir = project_root / "data/preprocessed"

    report_dir = project_root / "reports/feature_ablation"
    report_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Load training data
    # --------------------------------------------------

    print("\nLoading training features and target...")

    X_train = pd.read_csv(input_dir / "X_train.csv")

    y_train = pd.read_csv(
        input_dir / "y_train.csv"
    )["fraud_flag"]

    groups_train = pd.read_csv(
        trace_dir / "train_customer_ids.csv"
    )["customer_id"]

    print("Training shape:", X_train.shape)
    print("Training fraud cases:", int((y_train == 1).sum()))

    if not (
        len(X_train) == len(y_train) == len(groups_train)
    ):
        raise ValueError("Training data alignment problem.")

    if y_train.nunique() != 2:
        raise ValueError("Target must contain both classes.")

    # --------------------------------------------------
    # 3. Define feature groups
    # --------------------------------------------------

    synthetic_features = [
        "unusual_location_flag",
        "unusual_time_flag",
        "high_velocity_flag",
        "amount_deviation_ratio"
    ]

    redundant_features = [
        "log_transaction_amount"
    ]

    missing_features = [
        col for col in synthetic_features + redundant_features
        if col not in X_train.columns
    ]

    if missing_features:
        raise ValueError(
            f"Expected features not found: {missing_features}"
        )

    # --------------------------------------------------
    # 4. Create three feature experiments
    # --------------------------------------------------

    feature_sets = {

        "A_Baseline_All_Features": X_train.columns.tolist(),

        "B_Without_Synthetic_Rule_Features": [
            col for col in X_train.columns
            if col not in synthetic_features
        ],

        "C_Reduced_Without_Redundant_Features": [
            col for col in X_train.columns
            if col not in synthetic_features + redundant_features
        ]
    }

    print("\n========== FEATURE EXPERIMENTS ==========")

    for experiment, columns in feature_sets.items():

        print(f"\n{experiment}")
        print("Feature count:", len(columns))
        print("Features:", columns)

    # --------------------------------------------------
    # 5. Configure group-aware cross-validation
    # --------------------------------------------------

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "accuracy": "accuracy"
    }

    models = get_models()

    results = []

    # --------------------------------------------------
    # 6. Run experiments
    # --------------------------------------------------

    print("\nStarting feature ablation experiments...")

    for experiment_name, selected_features in feature_sets.items():

        print("\n" + "=" * 60)
        print("EXPERIMENT:", experiment_name)
        print("=" * 60)

        X_experiment = X_train[selected_features].copy()

        for model_name, model in models.items():

            print(f"\nEvaluating model: {model_name}")

            pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(X_experiment)
                    ),
                    (
                        "classifier",
                        clone(model)
                    )
                ]
            )

            scores = cross_validate(
                pipeline,
                X_experiment,
                y_train,
                groups=groups_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                return_train_score=False
            )

            result = {
                "experiment": experiment_name,
                "model": model_name,
                "feature_count": len(selected_features)
            }

            for metric in scoring:

                values = scores[f"test_{metric}"]

                result[f"{metric}_mean"] = values.mean()
                result[f"{metric}_std"] = values.std()

            results.append(result)

            print(
                "Average Precision:",
                round(result["average_precision_mean"], 4)
            )

            print(
                "ROC-AUC:",
                round(result["roc_auc_mean"], 4)
            )

            print(
                "Recall:",
                round(result["recall_mean"], 4)
            )

            print(
                "F1:",
                round(result["f1_mean"], 4)
            )

    # --------------------------------------------------
    # 7. Save results
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="average_precision_mean",
        ascending=False
    )

    output_path = report_dir / "feature_ablation_results.csv"

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n========== FINAL ABLATION RESULTS ==========")

    print(
        results_df[
            [
                "experiment",
                "model",
                "feature_count",
                "average_precision_mean",
                "average_precision_std",
                "roc_auc_mean",
                "recall_mean",
                "precision_mean",
                "f1_mean",
                "accuracy_mean"
            ]
        ].round(4).to_string(index=False)
    )

    # --------------------------------------------------
    # 8. Best model per experiment
    # --------------------------------------------------

    best_per_experiment = (
        results_df
        .sort_values(
            "average_precision_mean",
            ascending=False
        )
        .groupby("experiment")
        .first()
        .reset_index()
    )

    best_per_experiment.to_csv(
        report_dir / "best_model_per_experiment.csv",
        index=False
    )

    print("\n========== BEST MODEL PER EXPERIMENT ==========")

    print(
        best_per_experiment[
            [
                "experiment",
                "model",
                "average_precision_mean",
                "roc_auc_mean",
                "recall_mean",
                "precision_mean"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nResults saved to:", output_path)

    print("\nStep 10 completed successfully!")


if __name__ == "__main__":
    main()
