import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
from joblib import load
from utils import load_json

MODEL = Path("models/best_model.joblib")
THR = Path("models/threshold.json")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="CSV with same features as data/feature_table.csv (cols except churned and customer_id are used)")
    parser.add_argument("--output", type=str, required=True, help="Output CSV path with churn_proba and churn_pred")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    # If input is the feature_table, try to keep customer_id
    cust_id = df["customer_id"] if "customer_id" in df.columns else None
    X = df.drop(columns=[c for c in ["churned","customer_id"] if c in df.columns])

    model = load(MODEL)
    thr = load_json(THR)["threshold"]

    proba = model.predict_proba(X)[:,1]
    pred = (proba >= thr).astype(int)

    out = df.copy()
    out["churn_proba"] = proba
    out["churn_pred"] = pred
    out.to_csv(args.output, index=False)
    print(f"Scored file saved to {args.output}")

if __name__ == "__main__":
    main()
