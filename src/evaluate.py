import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import classification_report, roc_auc_score
from utils import load_json, save_json

DATA = Path("data/feature_table.csv")
MODEL = Path("models/best_model.joblib")
THR = Path("models/threshold.json")
REPORT = Path("reports/metrics.json")

def main():
    df = pd.read_csv(DATA)
    y = df["churned"].astype(int).values
    X = df.drop(columns=["churned","customer_id"])

    model = load(MODEL)
    thr = load_json(THR)["threshold"]

    proba = model.predict_proba(X)[:,1]
    pred_base = (proba >= 0.50).astype(int)
    pred_tuned = (proba >= thr).astype(int)

    auc = roc_auc_score(y, proba)
    rep_base = classification_report(y, pred_base, output_dict=True)
    rep_tuned = classification_report(y, pred_tuned, output_dict=True)

    out = {
        "auc": float(auc),
        "baseline": rep_base["1"],
        "tuned": rep_tuned["1"],
        "threshold": float(thr),
        "recall_improvement_abs": float(rep_tuned["1"]["recall"] - rep_base["1"]["recall"]),
        "recall_improvement_rel_pct": float(
            100.0 * (rep_tuned["1"]["recall"] - rep_base["1"]["recall"]) / max(1e-9, rep_base["1"]["recall"])
        ),
    }
    save_json(REPORT, out)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
