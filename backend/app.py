import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__)

MODEL_DIR = "models/federated"
TEST_FILE = "datasets/processed/global_test.csv"

# ---- load everything once, when the server starts ----
models = []
for i in (1, 2, 3):
    m = CatBoostClassifier()
    m.load_model(f"{MODEL_DIR}/client_{i}_model.cbm")
    models.append(m)

info = json.load(open(f"{MODEL_DIR}/class_weights.json"))
CLASSES = np.array(info["classes"])
WEIGHTS = np.array(info["weights"])  # rows = clients, columns = attack types
FEATURES = list(models[0].feature_names_)
_samples = {}


@app.after_request
def allow_dashboard(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response


def predict_row(row):
    """row = dict of feature name -> number. Returns the full answer."""
    frame = pd.DataFrame([[float(row[f]) for f in FEATURES]], columns=FEATURES)

    votes, probs = [], []
    for i, m in enumerate(models):
        full = np.zeros(len(CLASSES))
        full[np.searchsorted(CLASSES, m.classes_)] = m.predict_proba(frame)[0]
        probs.append(full)
        votes.append({"client": i + 1, "says": str(CLASSES[full.argmax()])})

    final = sum(w * p for w, p in zip(WEIGHTS, probs))
    best = int(final.argmax())
    label = str(CLASSES[best])

    # SHAP explanation from the client that has the most say for this type
    owner = int(WEIGHTS[:, best].argmax())
    shap_all = models[owner].get_feature_importance(Pool(frame), type="ShapValues")
    k = int(np.where(models[owner].classes_ == CLASSES[best])[0][0])
    values = shap_all[0, k, :-1]
    order = np.argsort(-np.abs(values))[:10]
    explanation = [{"feature": FEATURES[j],
                    "value": float(frame.iloc[0, j]),
                    "shap": float(values[j])} for j in order]

    top3 = np.argsort(-final)[:3]
    return {
        "prediction": label,
        "is_attack": label != "BENIGN",
        "confidence": float(final[best]),
        "top3": [{"class": str(CLASSES[j]), "score": float(final[j])} for j in top3],
        "client_votes": votes,
        "explained_by_client": owner + 1,
        "explanation": explanation,
    }


@app.route("/")
def home():
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard")
    return send_from_directory(folder, "index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "clients": len(models),
                    "features": len(FEATURES)})


@app.route("/info")
def get_info():
    trust = []
    path = "results/federated/trust_scores.csv"
    if os.path.exists(path):
        t = pd.read_csv(path)
        trust = t[t["Case"] == "Normal"].to_dict("records")
    return jsonify({"classes": CLASSES.tolist(), "features": FEATURES,
                    "client_weights_per_class": WEIGHTS.tolist(),
                    "trust_scores": trust})


@app.route("/metrics")
def metrics():
    path = "results/federated/class_count_test_results.txt"
    text = open(path).read() if os.path.exists(path) else ""
    return jsonify({"test_report": text})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    row = data.get("features", data)
    missing = [f for f in FEATURES if f not in row]
    if missing:
        return jsonify({"error": "missing features", "missing": missing[:10],
                        "total_missing": len(missing)}), 400
    return jsonify(predict_row(row))


@app.route("/predict_sample")
def predict_sample():
    """Demo helper: predict one row taken from the test data."""
    index = int(request.args.get("index", 0))
    if not _samples:
        df = pd.read_csv(TEST_FILE, nrows=2000)
        df.columns = df.columns.str.strip()
        _samples["df"] = df
    df = _samples["df"]
    if not 0 <= index < len(df):
        return jsonify({"error": f"index must be 0 to {len(df) - 1}"}), 400
    row = df.iloc[index]
    result = predict_row(row.to_dict())
    result["true_label"] = str(row["Label"])
    result["correct"] = result["prediction"] == result["true_label"]
    result["index"] = index
    return jsonify(result)


if __name__ == "__main__":
    print("Backend running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
