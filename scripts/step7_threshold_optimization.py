
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_predict
)

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)


def calculate_metrics(y_true, y_pred, y_probability):

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "f2": fbeta_score(
            y_true, y_pred, beta=2, zero_division=0
        ),

        "average_precision": average_precision_score(
            y_true, y_probability
        ),

        "roc_auc": roc_auc_score(
            y_true, y_probability
        )
    }


def main():

    print("\nStarting Step 7: Threshold Optimization")

    # --------------------------------------------------
    # 1. Define project paths
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]

    input_dir = project_root / "data/processed"
    trace_dir = project_root / "data/preprocessed"

    model_dir = project_root / "models/training"

    report_dir = (
        project_root / "reports/threshold_optimization"
    )

    report_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Load raw datasets
    # --------------------------------------------------

    print("\nLoading training and testing datasets...")

    X_train = pd.read_csv(
        input_dir / "X_train.csv"
    )

    X_test = pd.read_csv(
        input_dir / "X_test.csv"
    )

    y_train = pd.read_csv(
        input_dir / "y_train.csv"
    )["fraud_flag"]

    y_test = pd.read_csv(
        input_dir / "y_test.csv"
    )["fraud_flag"]

    # Customer IDs are required for grouped CV.
    groups_train = pd.read_csv(
        trace_dir / "train_customer_ids.csv"
    )["customer_id"]

    # IDs allow us to trace test predictions.
    test_customer_ids = pd.read_csv(
        trace_dir / "test_customer_ids.csv"
    )["customer_id"]

    test_transaction_ids = pd.read_csv(
        trace_dir / "test_transaction_ids.csv"
    )["transaction_id"]

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print(
        "Training fraud cases:",
        int((y_train == 1).sum())
    )

    print(
        "Testing fraud cases:",
        int((y_test == 1).sum())
    )

    # --------------------------------------------------
    # 3. Validate data alignment
    # --------------------------------------------------

    if not (
        len(X_train) == len(y_train) == len(groups_train)
    ):
        raise ValueError(
            "Training features, labels and customer IDs "
            "are not aligned."
        )

    if not (
        len(X_test)
        == len(y_test)
        == len(test_customer_ids)
        == len(test_transaction_ids)
    ):
        raise ValueError(
            "Testing features, labels and IDs "
            "are not aligned."
        )

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing feature columns do not match."
        )

    # --------------------------------------------------
    # 4. Load the complete fitted pipeline from Step 6
    # --------------------------------------------------

    print("\nLoading trained model pipeline...")

    model_path = (
        model_dir / "best_model_pipeline.joblib"
    )

    model_pipeline = joblib.load(model_path)

    classifier_name = (
        model_pipeline.named_steps["classifier"]
        .__class__.__name__
    )

    print("Loaded classifier:", classifier_name)

    # --------------------------------------------------
    # 5. Generate out-of-fold training probabilities
    # --------------------------------------------------

    print(
        "\nGenerating out-of-fold probabilities "
        "using grouped cross-validation..."
    )

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # cross_val_predict clones the pipeline and fits
    # a fresh copy on each training fold.
    #
    # Each fold gets its own fitted preprocessing pipeline.
    # Customer groups are kept separate between folds.

    oof_probabilities = cross_val_predict(
        model_pipeline,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    print("OOF probability generation completed.")

    # Save OOF results for analysis and traceability.
    oof_results = pd.DataFrame({
        "customer_id": groups_train,
        "actual_fraud_flag": y_train,
        "fraud_probability": oof_probabilities
    })

    oof_results.to_csv(
        report_dir / "oof_training_predictions.csv",
        index=False
    )

    # --------------------------------------------------
    # 6. Find the best threshold using F2
    # --------------------------------------------------

    print("\nFinding the best threshold using F2...")

    precision, recall, thresholds = precision_recall_curve(
        y_train,
        oof_probabilities
    )

    # Precision and recall have one extra entry
    # compared with the thresholds array.

    precision = precision[:-1]
    recall = recall[:-1]

    f2_scores = (
        5 * precision * recall
    ) / (
        4 * precision + recall + 1e-10
    )

    best_index = int(np.argmax(f2_scores))

    best_threshold = float(
        thresholds[best_index]
    )

    print("\n========== SELECTED THRESHOLD ==========")

    print("Best threshold:", round(best_threshold, 4))

    print(
        "OOF Precision:",
        round(float(precision[best_index]), 4)
    )

    print(
        "OOF Recall:",
        round(float(recall[best_index]), 4)
    )

    print(
        "OOF F2 Score:",
        round(float(f2_scores[best_index]), 4)
    )

    # --------------------------------------------------
    # 7. Evaluate on the untouched test dataset
    # --------------------------------------------------

    print("\nGenerating test probabilities...")

    # The saved pipeline was already fitted on all
    # training data in Step 6.
    # Do not refit it using the test data.

    y_test_probabilities = (
        model_pipeline.predict_proba(X_test)[:, 1]
    )

    # Default threshold: 0.50
    y_test_default = (
        y_test_probabilities >= 0.50
    ).astype(int)

    # Threshold selected using OOF training predictions.
    y_test_optimized = (
        y_test_probabilities >= best_threshold
    ).astype(int)

    # --------------------------------------------------
    # 8. Compare default and optimized thresholds
    # --------------------------------------------------

    default_metrics = calculate_metrics(
        y_test,
        y_test_default,
        y_test_probabilities
    )

    optimized_metrics = calculate_metrics(
        y_test,
        y_test_optimized,
        y_test_probabilities
    )

    comparison_df = pd.DataFrame([
        {
            "threshold": 0.50,
            **default_metrics
        },
        {
            "threshold": best_threshold,
            **optimized_metrics
        }
    ])

    comparison_df.to_csv(
        report_dir / "threshold_comparison.csv",
        index=False
    )

    print(
        "\n========== TEST THRESHOLD COMPARISON =========="
    )

    print(
        comparison_df.round(4).to_string(index=False)
    )

    # --------------------------------------------------
    # 9. Save optimized confusion matrix
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_test_optimized
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            "Actual Legitimate",
            "Actual Fraud"
        ],
        columns=[
            "Predicted Legitimate",
            "Predicted Fraud"
        ]
    )

    cm_df.to_csv(
        report_dir / "optimized_confusion_matrix.csv"
    )

    print("\n========== OPTIMIZED CONFUSION MATRIX ==========")

    print(cm_df)

    # --------------------------------------------------
    # 10. Save test predictions with transaction IDs
    # --------------------------------------------------

    predictions_df = pd.DataFrame({

        "transaction_id": test_transaction_ids,

        "customer_id": test_customer_ids,

        "actual_fraud_flag": y_test,

        "fraud_probability": y_test_probabilities,

        "default_prediction": y_test_default,

        "optimized_prediction": y_test_optimized

    })

    predictions_df.to_csv(
        report_dir / "threshold_predictions.csv",
        index=False
    )

    # --------------------------------------------------
    # 11. Save threshold configuration
    # --------------------------------------------------

    threshold_config = {

        "model": classifier_name,

        "threshold": best_threshold,

        "selection_metric": "F2",

        "selection_method": (
            "5-fold StratifiedGroupKFold "
            "out-of-fold training probabilities"
        ),

        "number_of_folds": 5,

        "random_state": 42

    }

    config_path = (
        report_dir / "threshold_config.json"
    )

    with open(config_path, "w") as file:

        json.dump(
            threshold_config,
            file,
            indent=4
        )

    print("\nSaved threshold configuration:", config_path)

    print("\nStep 7 completed successfully!")


if __name__ == "__main__":

    main()
