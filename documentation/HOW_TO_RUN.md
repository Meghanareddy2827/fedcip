# How to run the system

An Explainable Federated Learning System for Privacy-Preserving Cyberattack Classification

Run all commands from the project folder (`cd ~/fedcip`).

Packages needed: flwr, catboost, pandas, numpy, scikit-learn, flask, matplotlib.

## Step 1: Federated round (Flower)
Starts the server and the 3 clients. Each client sends its trained model. Raw data is not sent.

    python run_flower.py

Success message: `Global ensemble saved` and `FINISHED`.

## Step 2: Combine the models and test (class-count weighting)

    python final_test.py

Creates `models/federated/class_weights.json` and the test report.

## Step 3: Trust Engine

    python trust_engine.py

## Step 4: SHAP explanations

    python explain_samples.py

## Step 5: Backend and dashboard

    python backend/app.py

Open http://127.0.0.1:5000 in a browser. Press Ctrl+C in the backend window to stop it.

## Notes
- The local models were trained earlier with `models/train_local.py`.
- Flower runs one round, with all programs on one computer.
- The explanation (SHAP) comes from the client model with the most say for the predicted type.
