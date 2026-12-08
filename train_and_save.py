# Train the aware and unaware XGBoost pipelines and save them for the app.
# Run once: python train_and_save.py
import json

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from features import build_pipeline

COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
           "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
           "hours-per-week", "native-country", "income"]

# Load and merge adult.data + adult.test (same as the notebook)
read = dict(names=COLUMNS, skipinitialspace=True, na_values="?")
train = pd.read_csv("data/adult.data", **read)
test = pd.read_csv("data/adult.test", skiprows=1, **read)   # first line of adult.test is a comment
df = pd.concat([train, test], ignore_index=True)
df["income"] = df["income"].str.rstrip(".")                  # adult.test labels end with '.'

y = (df["income"] == ">50K").astype(int)
X = df.drop(columns="income")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)


def make_xgb():
    # Final parameters from Week 3 (search + early stopping)
    return XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=42,
                         colsample_bytree=0.5867, gamma=0.7821, learning_rate=0.0328, max_depth=6,
                         min_child_weight=2.5442, n_estimators=514, reg_lambda=0.2605, subsample=0.8271)


metrics = {}
for name, drop_sensitive in [("aware", False), ("unaware", True)]:
    pipe = build_pipeline(make_xgb(), drop_sensitive=drop_sensitive).fit(X_train, y_train)
    joblib.dump(pipe, f"model_{name}.joblib")

    # TPR for >50K = share of true >50K people that the model predicts as >50K
    pred = pipe.predict(X_test)
    pos = (y_test == 1).to_numpy()
    tpr = {s: float((pred[pos & (X_test["sex"] == s).to_numpy()] == 1).mean()) for s in ["Male", "Female"]}
    metrics[name] = {"tpr_men": tpr["Male"], "tpr_women": tpr["Female"],
                     "gap_pp": 100 * (tpr["Male"] - tpr["Female"]),
                     "roc_auc": float(roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))}
    print(name, metrics[name])

metrics["gap_kept"] = metrics["unaware"]["gap_pp"] / metrics["aware"]["gap_pp"]
print(f"Gap kept after removing sex and race: {metrics['gap_kept']:.0%}")
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Values for the input form, taken from X_train only
options = {
    "categories": {c: sorted(X_train[c].dropna().unique().tolist())
                   for c in X_train.select_dtypes(exclude="number").columns},
    "ranges": {c: [int(X_train[c].min()), int(X_train[c].max())]
               for c in X_train.select_dtypes("number").columns},
    # education name -> education-num, ordered from lowest to highest
    "education_num": {k: int(v) for k, v in
                      X_train.groupby("education")["education-num"].first().sort_values().items()},
    "fnlwgt_median": float(X_train["fnlwgt"].median()),
}
with open("options.json", "w") as f:
    json.dump(options, f, indent=2)
print("Saved model_aware.joblib, model_unaware.joblib, metrics.json, options.json")
