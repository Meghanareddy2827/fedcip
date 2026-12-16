import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score

# Uses VALIDATION data only. The test data stays untouched.
val = pd.read_csv("datasets/processed/global_validation.csv", low_memory=False)
val.columns = val.columns.str.strip()
X, y = val.drop(columns=["Label"]), val["Label"]
classes = np.array(sorted(y.unique()))

probs, counts = [], []
for i in (1, 2, 3):
    model = CatBoostClassifier()
    model.load_model(f"models/federated/client_{i}_model.cbm")
    full = np.zeros((len(X), len(classes)))
    full[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(X)
    probs.append(full)
    labels = pd.read_csv(f"datasets/processed/clients/client_{i}.csv",
                         usecols=["Label"])["Label"]
    counts.append(labels.value_counts().reindex(classes, fill_value=0).values)

counts = np.array(counts, dtype=float)
size_weights = counts.sum(axis=1) / counts.sum()
class_weights = counts / counts.sum(axis=0)

methods = {
    "Client 1 alone": probs[0],
    "Client 2 alone": probs[1],
    "Client 3 alone": probs[2],
    "By data size (now)": sum(w * p for w, p in zip(size_weights, probs)),
    "Equal say": sum(probs) / 3,
    "By class count": sum(w * p for w, p in zip(class_weights, probs)),
}

rows = []
for name, p in methods.items():
    pred = classes[p.argmax(axis=1)]
    rows.append({"Method": name,
                 "Accuracy": accuracy_score(y, pred),
                 "Macro_F1": f1_score(y, pred, average="macro", zero_division=0)})

table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv("results/federated/method_comparison_validation.csv", index=False)
