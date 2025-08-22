import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, classification_report, roc_auc_score
from joblib import dump
from utils import save_json

DATA = Path("data/feature_table.csv")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

SEED = 42

def pick_threshold(y_true, proba, min_precision=0.30):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # thresholds is len-1 compared to precision/recall
    best = {"threshold":0.5, "recall":0.0, "precision":0.0}
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        if p >= min_precision and r > best["recall"]:
            best = {"threshold": float(t), "recall": float(r), "precision": float(p)}
    return best

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    df = pd.read_csv(DATA)
    y = df["churned"].astype(int).values
    X = df.drop(columns=["churned","customer_id"])

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=args.seed, stratify=y)

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    # Two models
    logreg = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed))
    ])

    rf = Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=args.seed
        ))
    ])

    models = {"logreg": logreg, "random_forest": rf}
    results = {}

    best_model_name, best_auc = None, -1.0
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:,1]
        auc = roc_auc_score(y_test, proba)
        thr = pick_threshold(y_test, proba, min_precision=0.30)
        # baseline 0.50
        baseline_pred = (proba >= 0.50).astype(int)
        tuned_pred = (proba >= thr["threshold"]).astype(int)

        rep_base = classification_report(y_test, baseline_pred, output_dict=True)
        rep_tuned = classification_report(y_test, tuned_pred, output_dict=True)

        results[name] = {
            "auc": float(auc),
            "threshold": thr,
            "baseline": {"precision": rep_base["1"]["precision"], "recall": rep_base["1"]["recall"], "f1": rep_base["1"]["f1-score"]},
            "tuned": {"precision": rep_tuned["1"]["precision"], "recall": rep_tuned["1"]["recall"], "f1": rep_tuned["1"]["f1-score"]},
        }

        if auc > best_auc:
            best_auc = auc
            best_model_name = name

    best_pipe = models[best_model_name]
    # Use tuned threshold from the best model
    best_thr = results[best_model_name]["threshold"]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dump(best_pipe, MODEL_DIR / "best_model.joblib")
    save_json(MODEL_DIR / "threshold.json", {"threshold": best_thr["threshold"], "model": best_model_name})

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(REPORT_DIR / "train_summary.json", results)

    print("Training complete.")
    print(json.dumps({"best_model": best_model_name, "auc": best_auc, "threshold": best_thr}, indent=2))

if __name__ == "__main__":
    main()
