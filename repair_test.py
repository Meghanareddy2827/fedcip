import os
import shutil
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, "preprocessing")
from process_dataset import load_raw_data, clean_data, normalize_labels

df = normalize_labels(clean_data(load_raw_data()))
train, temp = train_test_split(df, test_size=0.30, random_state=42,
                               stratify=df["Label"])
val, test = train_test_split(temp, test_size=0.50, random_state=42,
                             stratify=temp["Label"])

cols = ["Destination Port", "Flow Duration", "Label"]

def same(new, path):
    old = pd.read_csv(path, usecols=cols)[cols]
    new = new[cols].head(len(old))
    return (len(new) == len(old)
            and (new["Label"].values == old["Label"].values).all()
            and (new.iloc[:, :2].values == old.iloc[:, :2].values).all())

folder = "datasets/processed/"
ok_val = same(val, folder + "global_validation.csv")
ok_test = same(test, folder + "global_test.csv")
print("New test rows:", len(test))
print("Validation matches:", ok_val, "| Old test matches:", ok_test)

if ok_val and ok_test and len(test) > 370000:
    backup = folder + "global_test_incomplete_backup.csv"
    if not os.path.exists(backup):
        shutil.copy(folder + "global_test.csv", backup)
    test.to_csv(folder + "global_test.csv", index=False)
    print("REPAIRED")
    print(test["Label"].value_counts())
else:
    print("NOT CHANGED. Send me this output.")
