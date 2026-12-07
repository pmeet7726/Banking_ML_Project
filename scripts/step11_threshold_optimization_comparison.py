
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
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

from banking_ml.models.train_models import get_models
from banking_ml.preprocessing.preprocessing import build_preprocessor


def find_best_f2_threshold(y_true, probabilities):

    """
    Find the threshold that maximizes F2 score.

    F2 gives recall more importance than precision.
    """

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    # The last precision and recall values have no matching threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    f2_scores = (
        5 * precision * recall
        / (4 * precision + recall + 1e-10)
    )

    best_index = int(np.argmax(f2_scores))

    return {
        "threshold": float(thresholds[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f2": float(f2_scores[best_index])
    }


def evaluate_at_threshold(y_true, probabilities, threshold):

    """
    Evaluate fraud predictions at a selected threshold.
    """

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "threshold": float(threshold),

        "accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "f2": fbeta_score(
            y_true,
            predictions,
            beta=2,
            zero_division=0
        ),

        "average_precision": average_precision_score(
            y_true,
            probabilities
        ),

        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "total_flagged": int(fp + tp)
    }

    return metrics, predictions, cm


def main():

    print("\nStarting Step 11: Threshold Optimization Comparison")

    # --------------------------------------------------
    # 1. Define project paths
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[1]

    input_dir = project_root / "data/processed"
    trace_dir = project_root / "data/preprocessed"

    model_dir = project_root / "models/threshold_comparison"

    report_dir = project_root / "reports/threshold_comparison"

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Load training and testing datasets
    # --------------------------------------------------

    print("\nLoading training and testing data...")

    X_train = pd.read_csv(input_dir / "X_train.csv")
    X_test = pd.read_csv(input_dir / "X_test.csv")

    y_train = pd.read_csv(
        input_dir / "y_train.csv"
    )["fraud_flag"]

    y_test = pd.read_csv(
        input_dir / "y_test.csv"
    )["fraud_flag"]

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

    # --------------------------------------------------
    # 3. Validate data alignment and customer separation
    # --------------------------------------------------

    if not (
        len(X_train) == len(y_train) == len(groups_train)
    ):
        raise ValueError("Training data alignment problem.")

    if not (
        len(X_test)
        == len(y_test)
        == len(test_customer_ids)
        == len(test_transaction_ids)
    ):
        raise ValueError("Testing data alignment problem.")

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and testing features do not match.")

    train_customers = set(groups_train)
    test_customers = set(test_customer_ids)

    customer_overlap = train_customers.intersection(
        test_customers
    )

    if customer_overlap:
        raise ValueError(
            "Customer overlap found between training and testing."
        )

    print("Customer overlap:", len(customer_overlap))

    # --------------------------------------------------
    # 4. Define Model A and Model B feature sets
    # --------------------------------------------------

    synthetic_features = [
        "unusual_location_flag",
        "unusual_time_flag",
        "high_velocity_flag",
        "amount_deviation_ratio"
    ]

    if not all(
        feature in X_train.columns
        for feature in synthetic_features
    ):
        raise ValueError("Required synthetic features are missing.")

    feature_sets = {

        "Model_A_Baseline": X_train.columns.tolist(),

        "Model_B_Reduced": [
            col for col in X_train.columns
            if col not in synthetic_features
        ]
    }

    # --------------------------------------------------
    # 5. Select Gradient Boosting
    # --------------------------------------------------

    models = get_models()

    selected_model = models["Gradient Boosting"]

    print("\nSelected algorithm: Gradient Boosting")

    # --------------------------------------------------
    # 6. Configure group-aware cross-validation
    # --------------------------------------------------

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []
    threshold_config = {}

    # --------------------------------------------------
    # 7. Run threshold optimization for both models
    # --------------------------------------------------

    for experiment_name, selected_features in feature_sets.items():

        print("\n" + "=" * 60)
        print("PROCESSING:", experiment_name)
        print("=" * 60)

        X_train_experiment = X_train[
            selected_features
        ].copy()

        X_test_experiment = X_test[
            selected_features
        ].copy()

        print("Number of features:", len(selected_features))

        # Build complete pipeline.
        # Preprocessing is fitted separately inside each CV fold.

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(X_train_experiment)
                ),
                (
                    "classifier",
                    clone(selected_model)
                )
            ]
        )

        # --------------------------------------------------
        # 7A. Generate out-of-fold training probabilities
        # --------------------------------------------------

        print("\nGenerating out-of-fold training probabilities...")

        oof_probabilities = cross_val_predict(
            pipeline,
            X_train_experiment,
            y_train,
            groups=groups_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1
        )[:, 1]

        if len(oof_probabilities) != len(y_train):
            raise ValueError("OOF prediction count does not match training data.")

        # --------------------------------------------------
        # 7B. Find optimal F2 threshold
        # --------------------------------------------------

        print("\nFinding optimal F2 threshold...")

        best_threshold = find_best_f2_threshold(
            y_train,
            oof_probabilities
        )

        threshold = best_threshold["threshold"]

        print("Optimal threshold:", round(threshold, 4))
        print("OOF precision:", round(best_threshold["precision"], 4))
        print("OOF recall:", round(best_threshold["recall"], 4))
        print("OOF F2:", round(best_threshold["f2"], 4))

        # Save OOF predictions for auditability.

        oof_df = pd.DataFrame({
            "actual_fraud_flag": y_train.values,
            "fraud_probability": oof_probabilities,
            "predicted_fraud_flag": (
                oof_probabilities >= threshold
            ).astype(int)
        })

        oof_df.to_csv(
            report_dir / f"{experiment_name}_oof_predictions.csv",
            index=False
        )

        # --------------------------------------------------
        # 7C. Fit final model on complete training data
        # --------------------------------------------------

        print("\nFitting final model on complete training data...")

        final_pipeline = clone(pipeline)

        final_pipeline.fit(
            X_train_experiment,
            y_train
        )

        # --------------------------------------------------
        # 7D. Save fitted model
        # --------------------------------------------------

        model_path = (
            model_dir / f"{experiment_name}_pipeline.joblib"
        )

        joblib.dump(
            final_pipeline,
            model_path
        )

        # --------------------------------------------------
        # 7E. Predict probabilities on untouched test data
        # --------------------------------------------------

        print("\nEvaluating on untouched test data...")

        test_probabilities = final_pipeline.predict_proba(
            X_test_experiment
        )[:, 1]

        # Evaluate at optimized threshold.

        optimized_metrics, optimized_predictions, cm = (
            evaluate_at_threshold(
                y_test,
                test_probabilities,
                threshold
            )
        )

        optimized_metrics["experiment"] = experiment_name
        optimized_metrics["feature_count"] = len(selected_features)
        optimized_metrics["oof_f2"] = best_threshold["f2"]

        results.append(optimized_metrics)

        # --------------------------------------------------
        # 7F. Save confusion matrix
        # --------------------------------------------------

        cm_df = pd.DataFrame(
            cm,
            index=["Actual Legitimate", "Actual Fraud"],
            columns=["Predicted Legitimate", "Predicted Fraud"]
        )

        cm_df.to_csv(
            report_dir / f"{experiment_name}_confusion_matrix.csv"
        )

        # --------------------------------------------------
        # 7G. Save test predictions
        # --------------------------------------------------

        predictions_df = pd.DataFrame({
            "transaction_id": test_transaction_ids,
            "customer_id": test_customer_ids,
            "actual_fraud_flag": y_test.values,
            "fraud_probability": test_probabilities,
            "predicted_fraud_flag": optimized_predictions
        })

        predictions_df.to_csv(
            report_dir / f"{experiment_name}_test_predictions.csv",
            index=False
        )

        # --------------------------------------------------
        # 7H. Save threshold configuration
        # --------------------------------------------------

        threshold_config[experiment_name] = {
            "algorithm": "Gradient Boosting",
            "features": selected_features,
            "threshold": float(threshold),
            "oof_precision": best_threshold["precision"],
            "oof_recall": best_threshold["recall"],
            "oof_f2": best_threshold["f2"],
            "saved_model": str(model_path)
        }

        print("\nTest confusion matrix:")
        print(cm_df)

        print("\nTest metrics:")

        for metric, value in optimized_metrics.items():

            if isinstance(value, (int, float, np.integer, np.floating)):
                print(f"{metric}: {value:.4f}")

    # --------------------------------------------------
    # 8. Save comparison results
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        report_dir / "threshold_optimization_comparison.csv",
        index=False
    )

    with open(
        report_dir / "threshold_config.json",
        "w"
    ) as file:

        json.dump(
            threshold_config,
            file,
            indent=4
        )

    # --------------------------------------------------
    # 9. Display final comparison
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL THRESHOLD OPTIMIZATION COMPARISON")
    print("=" * 75)

    comparison_columns = [
        "experiment",
        "feature_count",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "f2",
        "average_precision",
        "roc_auc",
        "false_positives",
        "false_negatives",
        "true_positives",
        "total_flagged"
    ]

    print(
        results_df[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nReports saved to:", report_dir)
    print("Models saved to:", model_dir)

    print("\nStep 11 completed successfully!")


if __name__ == "__main__":
    main()
