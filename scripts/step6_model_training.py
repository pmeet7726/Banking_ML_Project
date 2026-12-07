
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from banking_ml.models.train_models import get_models
from banking_ml.preprocessing.preprocessing import build_preprocessor


def main():

    print("\nStarting Step 6: Model Training")

    # 1. Define project paths
    project_root = Path(__file__).resolve().parents[1]

    input_dir = project_root / "data/processed"
    trace_dir = project_root / "data/preprocessed"

    model_dir = project_root / "models/training"
    report_dir = project_root / "reports/model_training"

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load RAW training and testing features
    # Preprocessing will happen inside each CV fold.
    print("\nLoading training and testing datasets...")

    X_train = pd.read_csv(input_dir / "X_train.csv")
    X_test = pd.read_csv(input_dir / "X_test.csv")

    y_train = pd.read_csv(
        input_dir / "y_train.csv"
    )["fraud_flag"]

    y_test = pd.read_csv(
        input_dir / "y_test.csv"
    )["fraud_flag"]

    # Load customer IDs for group-based splitting
    groups_train = pd.read_csv(
        trace_dir / "train_customer_ids.csv"
    )["customer_id"]

    test_customer_ids = pd.read_csv(
        trace_dir / "test_customer_ids.csv"
    )["customer_id"]

    test_transaction_ids = pd.read_csv(
        trace_dir / "test_transaction_ids.csv"
    )["transaction_id"]

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    print("Training fraud cases:", int((y_train == 1).sum()))
    print("Testing fraud cases:", int((y_test == 1).sum()))

    # 3. Validate row alignment
    if not (
        len(X_train) == len(y_train) == len(groups_train)
    ):
        raise ValueError(
            "Training features, labels and customer IDs are misaligned."
        )

    if not (
        len(X_test) == len(y_test)
        == len(test_customer_ids)
        == len(test_transaction_ids)
    ):
        raise ValueError(
            "Testing features, labels and IDs are misaligned."
        )

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing columns do not match."
        )

    # 4. Define group-aware cross-validation
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "average_precision": "average_precision",
        "roc_auc": "roc_auc"
    }

    # 5. Get models
    models = get_models()

    results = []
    pipelines = {}

    print("\nStarting 5-Fold Group Cross-Validation...")

    # 6. Train and evaluate each model
    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        # Preprocessing is part of the pipeline.
        # Each CV fold fits its own preprocessor.
        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(X_train)
                ),
                (
                    "classifier",
                    model
                )
            ]
        )

        pipelines[model_name] = pipeline

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            groups=groups_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )

        result = {
            "model": model_name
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
            "Recall:",
            round(result["recall_mean"], 4)
        )

        print(
            "F1 Score:",
            round(result["f1_mean"], 4)
        )

    # 7. Save cross-validation results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="average_precision_mean",
        ascending=False
    )

    results_df.to_csv(
        report_dir / "cross_validation_results.csv",
        index=False
    )

    print("\n========== CROSS-VALIDATION RESULTS ==========")

    print(
        results_df[
            [
                "model",
                "accuracy_mean",
                "precision_mean",
                "recall_mean",
                "f1_mean",
                "average_precision_mean",
                "roc_auc_mean"
            ]
        ].round(4).to_string(index=False)
    )

    # 8. Select the best model using CV Average Precision
    best_model_name = results_df.iloc[0]["model"]

    best_pipeline = pipelines[best_model_name]

    print("\nBest model:", best_model_name)

    # 9. Fit selected pipeline on all training data
    print("\nFitting selected pipeline on full training data...")

    best_pipeline.fit(
        X_train,
        y_train
    )

    # 10. Evaluate on untouched test data
    print("\nEvaluating selected model on test data...")

    y_test_pred = best_pipeline.predict(X_test)

    y_test_proba = best_pipeline.predict_proba(X_test)[:, 1]

    test_metrics = {
        "model": best_model_name,

        "accuracy": accuracy_score(
            y_test,
            y_test_pred
        ),

        "precision": precision_score(
            y_test,
            y_test_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            y_test_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_test,
            y_test_pred,
            zero_division=0
        ),

        "average_precision": average_precision_score(
            y_test,
            y_test_proba
        ),

        "roc_auc": roc_auc_score(
            y_test,
            y_test_proba
        )
    }

    metrics_df = pd.DataFrame([test_metrics])

    metrics_df.to_csv(
        report_dir / "test_metrics.csv",
        index=False
    )

    print("\n========== FINAL TEST RESULTS ==========")

    for metric, value in test_metrics.items():

        if metric != "model":
            print(f"{metric}: {value:.4f}")

    # 11. Save confusion matrix
    cm = confusion_matrix(
        y_test,
        y_test_pred
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Legitimate", "Actual Fraud"],
        columns=["Predicted Legitimate", "Predicted Fraud"]
    )

    cm_df.to_csv(
        report_dir / "confusion_matrix.csv"
    )

    print("\n========== CONFUSION MATRIX ==========")
    print(cm_df)

    # 12. Save classification report
    report = classification_report(
        y_test,
        y_test_pred,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report)

    with open(
        report_dir / "classification_report.txt",
        "w"
    ) as file:
        file.write(report)

    # 13. Save predictions with transaction traceability
    predictions_df = pd.DataFrame({
        "transaction_id": test_transaction_ids,
        "customer_id": test_customer_ids,
        "actual_fraud_flag": y_test.values,
        "predicted_fraud_flag": y_test_pred,
        "fraud_probability": y_test_proba
    })

    predictions_df.to_csv(
        report_dir / "test_predictions.csv",
        index=False
    )

    # 14. Save complete fitted pipeline
    # Includes both preprocessing and the trained model.
    model_path = model_dir / "best_model_pipeline.joblib"

    joblib.dump(
        best_pipeline,
        model_path
    )

    print("\nSaved best model pipeline:", model_path)

    print("\nStep 6 completed successfully!")


if __name__ == "__main__":
    main()
