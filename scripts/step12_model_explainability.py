
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

X_TEST_PATH = ROOT_DIR / "data" / "processed" / "X_test.csv"

MODEL_A_PATH = (
    ROOT_DIR / "models" / "threshold_comparison"
    / "Model_A_Baseline_pipeline.joblib"
)

MODEL_B_PATH = (
    ROOT_DIR / "models" / "threshold_comparison"
    / "Model_B_Reduced_pipeline.joblib"
)

OUTPUT_DIR = ROOT_DIR / "reports" / "model_explainability"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SAMPLE_SIZE = 500
RANDOM_STATE = 42


# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------

def convert_to_dense(data):

    if sparse.issparse(data):
        return data.toarray()

    return np.asarray(data)


# --------------------------------------------------
# EXPLAIN ONE MODEL
# --------------------------------------------------

def explain_model(model_name, model_path, X_test):

    print(f"\nStarting SHAP analysis for {model_name}")

    model_output_dir = OUTPUT_DIR / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    # Load the saved pipeline
    pipeline = joblib.load(model_path)

    # Retrieve fitted preprocessing and classifier
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    print("Model pipeline loaded successfully.")

    # Transform test data using the fitted preprocessor
    X_transformed = preprocessor.transform(X_test)

    X_transformed = convert_to_dense(X_transformed)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    print("Transformed test data shape:", X_transformed.shape)
    print("Number of transformed features:", len(feature_names))

    # Select a reproducible sample for SHAP
    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(SAMPLE_SIZE, len(X_transformed))

    sample_indices = rng.choice(
        len(X_transformed),
        size=sample_size,
        replace=False
    )

    X_sample = X_transformed[sample_indices]

    # Create SHAP TreeExplainer
    explainer = shap.TreeExplainer(classifier)

    shap_explanation = explainer(X_sample)

    # Handle different SHAP output formats
    shap_values = shap_explanation.values

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # Create a consistent SHAP Explanation object
    explanation = shap.Explanation(
        values=shap_values,
        base_values=shap_explanation.base_values,
        data=X_sample,
        feature_names=list(feature_names)
    )

    # --------------------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------

    importance = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": importance
    })

    importance_df = importance_df.sort_values(
        by="mean_absolute_shap",
        ascending=False
    )

    importance_path = (
        model_output_dir / "shap_feature_importance.csv"
    )

    importance_df.to_csv(importance_path, index=False)

    print("\nTop 10 important features:")

    print(importance_df.head(10).to_string(index=False))

    # --------------------------------------------------
    # SHAP SUMMARY PLOT
    # --------------------------------------------------

    plt.figure()

    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(f"{model_name} - SHAP Summary")

    plt.tight_layout()

    plt.savefig(
        model_output_dir / "shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------
    # SHAP BAR PLOT
    # --------------------------------------------------

    plt.figure()

    shap.plots.bar(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(f"{model_name} - SHAP Feature Importance")

    plt.tight_layout()

    plt.savefig(
        model_output_dir / "shap_bar.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------
    # INDIVIDUAL TRANSACTION EXPLANATION
    # --------------------------------------------------

    plt.figure()

    shap.plots.waterfall(
        explanation[0],
        max_display=15,
        show=False
    )

    plt.title(f"{model_name} - Individual Transaction")

    plt.tight_layout()

    plt.savefig(
        model_output_dir / "shap_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSaved SHAP reports to:", model_output_dir)

    print(f"SHAP analysis completed for {model_name}.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n========== STEP 12: MODEL EXPLAINABILITY ==========")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load original test features
    X_test = pd.read_csv(X_TEST_PATH)

    print("\nTest dataset shape:", X_test.shape)

    # Explain Model A
    explain_model(
        "Model_A_Baseline",
        MODEL_A_PATH,
        X_test
    )

    # Explain Model B
    explain_model(
        "Model_B_Reduced",
        MODEL_B_PATH,
        X_test
    )

    print("\n========== STEP 12 COMPLETED ==========")


if __name__ == "__main__":
    main()
