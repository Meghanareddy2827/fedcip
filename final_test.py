import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, confusion_matrix

test = pd.read_csv("datasets/processed/global_test.csv", low_memory=False)
test.columns = test.columns.str.strip()
X, y = test.drop(columns=["Label"]), test["Label"]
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
weights = counts / counts.sum(axis=0)
pred = classes[sum(w * p for w, p in zip(weights, probs)).argmax(axis=1)]

report = classification_report(y, pred, labels=classes, zero_division=0, digits=4)
matrix = pd.DataFrame(confusion_matrix(y, pred, labels=classes),
                      index=classes, columns=classes)
print(report)
with open("results/federated/class_count_test_results.txt", "w") as f:
    f.write(report + "\n" + matrix.to_string())
with open("models/federated/class_weights.json", "w") as f:
    json.dump({"classes": classes.tolist(), "weights": weights.tolist()}, f, indent=2)
