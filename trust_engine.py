import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score

LIMIT = 0.5  # a client with trust below this is ignored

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


def trust_score(p, seen):
    """Average detection rate on the types this client was trained on."""
    pred = classes[p.argmax(axis=1)]
    return float(np.mean([(pred[y.values == c] == c).mean()
                          for c in classes[seen > 0]]))


def combine(all_probs, trust):
    used = np.where(trust >= LIMIT, trust, 0.0)
    w = counts / counts.sum(axis=0) * used[:, None]
    total = w.sum(axis=0)
    w = np.divide(w, total, out=np.zeros_like(w), where=total > 0)
    pred = classes[sum(wi * p for wi, p in zip(w, all_probs)).argmax(axis=1)]
    return f1_score(y, pred, average="macro", zero_division=0)


# FAKE BAD CLIENT: client 2's answers are deliberately shifted to wrong types.
# This is only in memory. No model file is changed.
attacked = [probs[0], np.roll(probs[1], 1, axis=1), probs[2]]

rows, scores = [], []
for name, group in (("Normal", probs), ("Client 2 is bad", attacked)):
    trust = np.array([trust_score(p, c) for p, c in zip(group, counts)])
    for i, t in enumerate(trust, 1):
        scores.append({"Case": name, "Client": i, "Trust": round(float(t), 4),
                       "Used": bool(t >= LIMIT)})
    rows.append({"Case": name,
                 "Macro_F1_without_trust": combine(group, np.ones(3)),
                 "Macro_F1_with_trust": combine(group, trust)})

for title, data, file in (("TRUST SCORES", scores, "trust_scores.csv"),
                          ("RESULTS", rows, "trust_results.csv")):
    table = pd.DataFrame(data)
    print(f"\n{title}\n{table.to_string(index=False)}")
    table.to_csv(f"results/federated/{file}", index=False)
