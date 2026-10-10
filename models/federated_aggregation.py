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
# FEDCIP - FEDERATED CATBOOST AGGREGATION
# ============================================================

MODEL_DIR = "models/local_models"

VALIDATION_FILE = "datasets/processed/global_validation.csv"

RESULT_DIR = "results/federated"

TARGET = "Label"


# ============================================================
# CLIENT INFORMATION
# ============================================================

CLIENTS = {
    "client_1": {
        "model": "client_1_model.cbm",
        "samples": 1000051
    },

    "client_2": {
        "model": "client_2_model.cbm",
        "samples": 411066
    },

    "client_3": {
        "model": "client_3_model.cbm",
        "samples": 353441
    }
}


# ============================================================
# GLOBAL CLASS LIST
# ============================================================

GLOBAL_CLASSES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack - Brute Force",
    "Web Attack - Sql Injection",
    "Web Attack - XSS"
]


os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD VALIDATION DATA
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
    print("Number of validation samples:", len(y))
    print("Number of classes:", y.nunique())

    return X, y


# ============================================================
# CALCULATE CLIENT WEIGHTS
# ============================================================

def calculate_client_weights():

    total_samples = sum(
        client["samples"]
        for client in CLIENTS.values()
    )

    weights = {}

    print("\nClient aggregation weights:")
    print("-" * 50)

    for client_name, client in CLIENTS.items():

        weight = client["samples"] / total_samples

        weights[client_name] = weight

        print(
            f"{client_name}: "
            f"{client['samples']} samples "
            f"-> weight = {weight:.6f}"
        )

    print(
        f"\nTotal weight: {sum(weights.values()):.6f}"
    )

    return weights


# ============================================================
# LOAD LOCAL MODELS
# ============================================================

def load_local_models():

    models = {}

    print("\nLoading local CatBoost models...")
    print("-" * 50)

    for client_name, client in CLIENTS.items():

        model_path = os.path.join(
            MODEL_DIR,
            client["model"]
        )

        print(
            f"Loading {client_name}: "
            f"{model_path}"
        )

        model = CatBoostClassifier()

        model.load_model(model_path)

        models[client_name] = model

        print(
            f"{client_name} loaded successfully."
        )

    return models


# ============================================================
# ALIGN CLIENT PROBABILITIES
# ============================================================

def align_probabilities(
    model,
    probabilities
):

    aligned = np.zeros(
        (
            probabilities.shape[0],
            len(GLOBAL_CLASSES)
        ),
        dtype=np.float64
    )

    model_classes = list(
        model.classes_
    )

    for local_index, class_name in enumerate(model_classes):

        if class_name in GLOBAL_CLASSES:

            global_index = GLOBAL_CLASSES.index(
                class_name
            )

            aligned[:, global_index] = (
                probabilities[:, local_index]
            )

    return aligned


# ============================================================
# FEDERATED PROBABILITY AGGREGATION
# ============================================================

def federated_aggregate(
    models,
    X,
    client_weights
):

    print("\nGenerating federated predictions...")
    print("-" * 50)

    aggregated_probabilities = np.zeros(
        (
            len(X),
            len(GLOBAL_CLASSES)
        ),
        dtype=np.float64
    )

    for client_name, model in models.items():

        print(
            f"\nPredicting with {client_name}..."
        )

        probabilities = model.predict_proba(X)

        print(
            f"{client_name} probability shape: "
            f"{probabilities.shape}"
        )

        aligned_probabilities = (
            align_probabilities(
                model,
                probabilities
            )
        )

        weight = client_weights[
            client_name
        ]

        aggregated_probabilities += (
            weight * aligned_probabilities
        )

        print(
            f"{client_name} aggregation weight: "
            f"{weight:.6f}"
        )

    # --------------------------------------------------------
    # Final global prediction
    # --------------------------------------------------------

    prediction_indices = np.argmax(
        aggregated_probabilities,
        axis=1
    )

    predictions = np.array(
        [
            GLOBAL_CLASSES[index]
            for index in prediction_indices
        ]
    )

    return (
        predictions,
        aggregated_probabilities
    )


# ============================================================
# EVALUATE FEDERATED MODEL
# ============================================================

def evaluate_federated_model(
    y_true,
    y_pred
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=GLOBAL_CLASSES,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=GLOBAL_CLASSES,
        average="weighted",
        zero_division=0
    )

    print("\n" + "=" * 70)
    print("FEDERATED AGGREGATION RESULTS")
    print("=" * 70)

    print(
        f"\nAccuracy    : {accuracy:.4f}"
    )

    print(
        f"Macro F1    : {macro_f1:.4f}"
    )

    print(
        f"Weighted F1 : {weighted_f1:.4f}"
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=GLOBAL_CLASSES,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=GLOBAL_CLASSES
    )

    cm_df = pd.DataFrame(
        cm,
        index=GLOBAL_CLASSES,
        columns=GLOBAL_CLASSES
    )

    return (
        accuracy,
        macro_f1,
        weighted_f1,
        report,
        cm_df
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    accuracy,
    macro_f1,
    weighted_f1,
    report,
    confusion_matrix_df
):

    result_file = os.path.join(
        RESULT_DIR,
        "federated_validation_results.txt"
    )

    with open(
        result_file,
        "w"
    ) as file:

        file.write(
            "=" * 70 + "\n"
        )

        file.write(
            "FEDERATED CATBOOST VALIDATION RESULTS\n"
        )

        file.write(
            "=" * 70 + "\n\n"
        )

        file.write(
            f"Validation samples: "
            f"{len(confusion_matrix_df.sum(axis=1))}\n\n"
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

        file.write(
            "Classification Report:\n"
        )

        file.write(report)

        file.write(
            "\n\nConfusion Matrix:\n"
        )

        file.write(
            confusion_matrix_df.to_string()
        )

    print("\nResults saved:")
    print(result_file)

    # --------------------------------------------------------
    # Save metrics separately
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(
        [{
            "Accuracy": accuracy,
            "Macro_F1": macro_f1,
            "Weighted_F1": weighted_f1
        }]
    )

    metrics_file = os.path.join(
        RESULT_DIR,
        "federated_validation_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_file,
        index=False
    )

    print(
        "Metrics saved:"
    )

    print(metrics_file)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FEDCIP - FEDERATED CATBOOST AGGREGATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Step 1: Load validation data
    # --------------------------------------------------------

    X, y = load_validation_data()

    # --------------------------------------------------------
    # Step 2: Calculate client weights
    # --------------------------------------------------------

    client_weights = (
        calculate_client_weights()
    )

    # --------------------------------------------------------
    # Step 3: Load local models
    # --------------------------------------------------------

    models = load_local_models()

    # --------------------------------------------------------
    # Step 4: Aggregate predictions
    # --------------------------------------------------------

    y_pred, probabilities = (
        federated_aggregate(
            models,
            X,
            client_weights
        )
    )

    # --------------------------------------------------------
    # Step 5: Evaluate
    # --------------------------------------------------------

    (
        accuracy,
        macro_f1,
        weighted_f1,
        report,
        confusion_matrix_df
    ) = evaluate_federated_model(
        y,
        y_pred
    )

    # --------------------------------------------------------
    # Step 6: Save results
    # --------------------------------------------------------

    save_results(
        accuracy,
        macro_f1,
        weighted_f1,
        report,
        confusion_matrix_df
    )

    print("\n" + "=" * 70)
    print("FEDERATED AGGREGATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()