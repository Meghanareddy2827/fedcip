# An Explainable Federated Learning System for Privacy-Preserving Cyberattack Classification

B.Tech CSE (AI & ML) major project.

The system classifies network traffic as benign or as one of 14 attack types. Three enterprise clients keep their network data local. Only trained models are sent to the server. (The repository folder is named `fedcip`; this is only the repository name.)

## How it works

1. **Data:** CICIDS2017, split into three clients with different (non-IID) traffic mixes.
2. **Local training:** each client trains its own CatBoost model (`models/train_local.py`).
3. **Federated step (Flower):** the three clients send their trained models to the server in one round. Raw data is not sent.
4. **Combining the models:** CatBoost models are trees, so they cannot be averaged like neural network weights. The system combines the **predicted probabilities** (a weighted ensemble). For each attack type, a client has more say if it saw more examples of that type.
5. **Trust Engine:** each client gets a trust score from its detection rate on the attack types it learned, measured on validation data. A client below 0.5 is ignored.
6. **Explainability:** SHAP values (CatBoost's built-in TreeSHAP) show which network features pushed the decision.
7. **Backend and dashboard:** a Flask backend serves predictions and explanations, and a web dashboard displays them.

## Data

| Item | Value |
|---|---|
| Raw records | 2,830,743 |
| After removing duplicates and invalid rows | 2,520,798 |
| Input features | 78 |
| Classes | 15 |
| Train / validation / test | 1,764,558 / 378,120 / 378,120 |
| Client training records | 1,000,051 / 411,066 / 353,441 |

The dataset is very imbalanced. Some attack types have only a handful of records.

## Results (held-out test data, 378,120 records)

| Metric | Value |
|---|---|
| Accuracy | 97.51% |
| Macro F1 | 68.22% |
| Weighted F1 | 98.29% |

Validation macro F1, used to choose the combining method:

| Method | Macro F1 |
|---|---|
| Client 1 alone | 60.5% |
| Client 2 alone | 64.3% |
| Client 3 alone | 62.9% |
| Weighted by data size | 63.2% |
| Equal say | 64.1% |
| **Weighted by class count (used)** | **66.9%** |

Trust Engine test (validation data, **simulated** bad client): when Client 2's answers were deliberately shifted, macro F1 fell from 66.9% to 57.7% without the Trust Engine, and to 63.7% with it.

## Limitations

- Flower runs **one round**, with the server and clients on one computer.
- Flower sends models that were already trained locally.
- Raw data stays local, but there is no encryption or differential privacy. Trained models can still leak some information.
- Some rare classes (Heartbleed, SQL Injection, Infiltration) have very few test records, so their scores are unstable. Several rare classes have many false alarms (for example Bot precision is about 4.6%).
- The Trust Engine was tested only against a simulated bad client.
- The SHAP explanation comes from one client model (the one with the most say for the predicted type), not from the whole combined system. Destination Port is a strong feature, which may not transfer to other networks.
- Only one dataset (CICIDS2017) was used.

## Project structure

    backend/app.py                       Flask backend
    dashboard/index.html                 Web dashboard
    federated/server/flower_server.py    Flower server
    federated/client/flower_client.py    Flower client
    models/train_local.py                Local CatBoost training
    models/local_models/                 Trained local models
    models/federated/                    Models received by the server and class weights
    preprocessing/                       Data loading, cleaning and splitting
    run_flower.py                        Runs the server and 3 clients together
    final_test.py                        Combines the models and tests them
    trust_engine.py                      Trust scores and bad-client test
    explain_samples.py                   SHAP explanations
    results/                             Saved results
    documentation/HOW_TO_RUN.md          Step-by-step run guide

## How to run

Python 3.13 was used. Install the packages:

    pip install -r requirements.txt

The dataset and processed files are not stored in the repository. See `documentation/HOW_TO_RUN.md` for the run steps, then open http://127.0.0.1:5000 after starting `python backend/app.py`.
