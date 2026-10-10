import os
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# FEDCIP - LOCAL CATBOOST TRAINING
# ============================================================

CLIENT_DIR = "datasets/processed/clients"

MODEL_DIR = "models/local_models"
RESULT_DIR = "results/local_training"

TARGET = "Label"
RANDOM_SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# CLIENT CONFIGURATION
# ============================================================

CLIENTS = {
    "client_1": "client_1.csv",
    "client_2": "client_2.csv",
    "client_3": "client_3.csv"
}


# ============================================================
# LOAD CLIENT DATA
# ============================================================

def load_client_data(client_file):

    path = os.path.join(CLIENT_DIR, client_file)

    print("\nLoading:", path)

    df = pd.read_csv(path, low_memory=False)

    df.columns = df.columns.str.strip()

    print("Shape:", df.shape)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return X, y


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(y):

    classes = np.unique(y)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y
    )

    # Keep the original string labels.
    # Example: "BENIGN", "DDoS", "PortScan"
    class_weights = {
        cls: float(weight)
        for cls, weight in zip(classes, weights)
    }

    return class_weights


# ============================================================
# TRAIN LOCAL MODEL
# ============================================================

def train_client(client_name, client_file):

    print("\n" + "=" * 70)
    print(f"TRAINING {client_name.upper()}")
    print("=" * 70)

    # --------------------------------------------------------
    # Load client dataset
    # --------------------------------------------------------

    X_train, y_train = load_client_data(client_file)

    print("\nNumber of features:", X_train.shape[1])
    print("Number of training samples:", len(X_train))
    print("Number of classes:", y_train.nunique())

    print("\nLocal class distribution:")
    print(y_train.value_counts().sort_index())

    # --------------------------------------------------------
    # Calculate class weights
    # --------------------------------------------------------

    class_weights = calculate_class_weights(y_train)

    print("\nClass weights:")

    for cls, weight in sorted(class_weights.items()):
        print(f"{cls}: {weight:.4f}")

    # --------------------------------------------------------
    # Create CatBoost model
    # --------------------------------------------------------

    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",

        iterations=150,
        learning_rate=0.1,
        depth=7,

        random_seed=RANDOM_SEED,

        class_weights=class_weights,

        verbose=25
    )

    # --------------------------------------------------------
    # Train local model
    # --------------------------------------------------------

    print("\nStarting local training...")

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Save local model
    # --------------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        f"{client_name}_model.cbm"
    )

    model.save_model(model_path)

    print("\nModel saved:")
    print(model_path)

    # --------------------------------------------------------
    # Save training information
    # --------------------------------------------------------

    metrics_path = os.path.join(
        RESULT_DIR,
        f"{client_name}_training.txt"
    )

    with open(metrics_path, "w") as file:

        file.write(f"Client: {client_name}\n")
        file.write(f"Training samples: {len(X_train)}\n")
        file.write(f"Features: {X_train.shape[1]}\n")
        file.write(f"Classes: {y_train.nunique()}\n\n")

        file.write("Class distribution:\n")
        file.write(
            y_train.value_counts()
            .sort_index()
            .to_string()
        )

        file.write("\n\nClass weights:\n")

        for cls, weight in sorted(class_weights.items()):
            file.write(f"{cls}: {weight:.6f}\n")

        file.write("\n\nIterations:\n")
        file.write("150\n")

    print("Training information saved:")
    print(metrics_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FEDCIP - LOCAL CLIENT TRAINING")
    print("=" * 70)

    for client_name, client_file in CLIENTS.items():

        train_client(
            client_name,
            client_file
        )

    print("\n" + "=" * 70)
    print("ALL LOCAL CLIENT TRAINING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()