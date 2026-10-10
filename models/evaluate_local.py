import os
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# FEDCIP - LOCAL MODEL EVALUATION
# ============================================================

MODEL_DIR = "models/local_models"
VALIDATION_FILE = "datasets/processed/global_validation.csv"
RESULT_DIR = "results/local_evaluation"

TARGET = "Label"

os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# CLIENT MODELS
# ============================================================

CLIENT_MODELS = {
    "client_1": "client_1_model.cbm",
    "client_2": "client_2_model.cbm",
    "client_3": "client_3_model.cbm"
}


# ============================================================
# LOAD GLOBAL VALIDATION DATA
# ============================================================

def load_validation_data():

    print("\nLoading global validation dataset...")

    df = pd.read_csv(
        VALIDATION_FILE,
        low_memory=False
    )

    df.columns = df.columns.str.strip()

    print("Validation shape:", df.shape)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    print("Number of features:", X.shape[1])
    print("Number of classes:", y.nunique())

    return X, y


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(client_name, model_file, X, y):

    print("\n" + "=" * 70)
    print(f"EVALUATING {client_name.upper()}")
    print("=" * 70)

    model_path = os.path.join(
        MODEL_DIR,
        model_file
    )

    print("Loading model:", model_path)

    model = CatBoostClassifier()

    model.load_model(model_path)

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    y_pred = model.predict(X)

    # CatBoost returns a 2D array
    y_pred = np.asarray(y_pred).reshape(-1)

    print("Predictions generated.")

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y,
        y_pred
    )

    macro_f1 = f1_score(
        y,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print("\nEvaluation Results")
    print("-" * 50)
    print(f"Accuracy    : {accuracy:.4f}")
    print(f"Macro F1    : {macro_f1:.4f}")
    print(f"Weighted F1 : {weighted_f1:.4f}")

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y,
        y_pred,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    labels = sorted(
        set(y.unique()) | set(y_pred)
    )

    cm = confusion_matrix(
        y,
        y_pred,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    result_file = os.path.join(
        RESULT_DIR,
        f"{client_name}_validation_results.txt"
    )

    with open(result_file, "w") as file:

        file.write("=" * 70 + "\n")
        file.write(f"{client_name.upper()} VALIDATION RESULTS\n")
        file.write("=" * 70 + "\n\n")

        file.write(
            f"Validation samples: {len(y)}\n"
        )

        file.write(
            f"Accuracy: {accuracy:.6f}\n"
        )

        file.write(
            f"Macro F1: {macro_f1:.6f}\n"
        )

        file.write(
            f"Weighted F1: {weighted_f1:.6f}\n\n"
        )

        file.write("Classification Report:\n")
        file.write(report)

        file.write("\n\nConfusion Matrix:\n")
        file.write(cm_df.to_string())

    print("\nResults saved:")
    print(result_file)

    # --------------------------------------------------------
    # Return metrics
    # --------------------------------------------------------

    return {
        "Client": client_name,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FEDCIP - LOCAL MODEL EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load validation data once
    # --------------------------------------------------------

    X, y = load_validation_data()

    results = []

    # --------------------------------------------------------
    # Evaluate all clients
    # --------------------------------------------------------

    for client_name, model_file in CLIENT_MODELS.items():

        metrics = evaluate_model(
            client_name,
            model_file,
            X,
            y
        )

        results.append(metrics)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    summary_file = os.path.join(
        RESULT_DIR,
        "local_models_summary.csv"
    )

    results_df.to_csv(
        summary_file,
        index=False
    )

    print("\n" + "=" * 70)
    print("LOCAL MODEL EVALUATION COMPLETED")
    print("=" * 70)

    print("\nSummary:")
    print(results_df.to_string(index=False))

    print("\nSummary saved:")
    print(summary_file)


if __name__ == "__main__":
    main()