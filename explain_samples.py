import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

os.makedirs("results/explainability", exist_ok=True)

test = pd.read_csv("datasets/processed/global_test.csv", nrows=30000)
test.columns = test.columns.str.strip()
X, y = test.drop(columns=["Label"]), test["Label"]

info = json.load(open("models/federated/class_weights.json"))
classes = np.array(info["classes"])
weights = np.array(info["weights"])  # rows = clients, columns = classes

models, probs = [], []
for i in (1, 2, 3):
    m = CatBoostClassifier()
    m.load_model(f"models/federated/client_{i}_model.cbm")
    models.append(m)
    full = np.zeros((len(X), len(classes)))
    full[:, np.searchsorted(classes, m.classes_)] = m.predict_proba(X)
    probs.append(full)

pred = classes[sum(w * p for w, p in zip(weights, probs)).argmax(axis=1)]

predicted_here = set(pred)
wanted = [c for c in ("BENIGN", "DDoS", "PortScan") if c in predicted_here]
wanted = wanted or sorted(predicted_here)[:3]

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    print("matplotlib is missing, so pictures are skipped.")

for cls in wanted:
    # first row that is predicted as this class AND is really this class
    rows = np.where((pred == cls) & (y.values == cls))[0]
    if len(rows) == 0:
        continue
    row = rows[0]
    c_idx = int(np.where(classes == cls)[0][0])
    owner = int(weights[:, c_idx].argmax())  # client with most say for this type
    model = models[owner]

    shap_all = model.get_feature_importance(Pool(X.iloc[[row]]), type="ShapValues")
    k = int(np.where(model.classes_ == cls)[0][0])
    values = shap_all[0, k, :-1]  # last column is the base value
    top = pd.DataFrame({"Feature": X.columns, "Value": X.iloc[row].values,
                        "SHAP": values})
    top = top.reindex(top["SHAP"].abs().sort_values(ascending=False).index).head(10)

    name = cls.replace(" ", "_")
    top.to_csv(f"results/explainability/shap_{name}.csv", index=False)
    print(f"\nPrediction: {cls} (explained with client {owner + 1}'s model)")
    print(top.to_string(index=False))

    if plt:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        t = top.iloc[::-1]
        ax.barh(t["Feature"], t["SHAP"],
                color=["#d62728" if v > 0 else "#1f77b4" for v in t["SHAP"]])
        ax.set_title(f"Why the system predicted: {cls}")
        ax.set_xlabel("Push towards this prediction (red) or away (blue)")
        fig.tight_layout()
        fig.savefig(f"results/explainability/shap_{name}.png", dpi=150)
        plt.close(fig)
