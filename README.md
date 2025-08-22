# Customer Churn Prediction (Python · scikit‑learn · SQL · Tableau)

A complete, runnable churn prediction project that:
- Generates synthetic customer + transaction data
- Stores raw data in SQLite via Python + SQL
- Builds a feature table with SQL aggregations (RFM, usage, recency)
- Trains Logistic Regression and Random Forest with a clean preprocessing pipeline
- Tunes the decision threshold to **improve recall** (often ≥15% vs baseline 0.50 threshold)
- Exports a Tableau-ready CSV and a sample Tableau dashboard brief
- Includes CLI scripts (`make_dataset.py`, `build_features.py`, `train.py`, `evaluate.py`, `predict.py`)

> Works fully offline with synthetic data, so you can run it end-to-end right away.

---

## 1) Quickstart

```bash
# 1) Create & activate a virtual environment (recommended)
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Generate data → SQLite and CSV
python src/make_dataset.py

# 4) Build features from SQL (joins + aggregations)
python src/build_features.py

# 5) Train models (LogReg + RandomForest), auto-threshold tuning for better recall
python src/train.py

# 6) Evaluate (prints metrics and comparison with baseline threshold 0.50)
python src/evaluate.py

# 7) Predict on new data (optional)
python src/predict.py --input data/feature_table.csv --output data/scored.csv
```

Artifacts will be saved to:
- `data/churn.db` (SQLite with raw tables)
- `data/feature_table.csv` (model-ready features; also for Tableau)
- `models/best_model.joblib` and `models/threshold.json`
- `reports/metrics.json` (evaluation metrics and comparisons)

---

## 2) Tableau

- Open Tableau Desktop (or Public), then **connect to `data/feature_table.csv`**.
- Suggested visuals:
  - Churn Rate by Contract Type / Region (bar)
  - Recall vs Precision at Saved Threshold (text)
  - Feature Distributions for Churned vs Non-churned (box or histogram)
  - Customer List with Predicted Probability (table, sorted desc by `churn_proba`)
- A helper CSV is provided in `data/feature_table.csv`. See `dashboards/tableau/README_tableau.md` for a step-by-step starter layout.

---

## 3) Git push (instructions)

```bash
# Initialize a local repo
git init
git add .
git commit -m "Initial commit: churn prediction project"

# Create a new repo on GitHub (via web UI) and copy its HTTPS URL, then:
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```

---

## 4) Project Structure

```
churn-ml/
├─ data/
│  ├─ raw/                      # synthetic raw CSVs
│  ├─ churn.db                  # SQLite created by make_dataset.py
│  └─ feature_table.csv         # model-ready table (and for Tableau)
├─ sql/
│  ├─ schema.sql                # DDL for raw tables
│  └─ queries.sql               # feature engineering queries
├─ src/
│  ├─ make_dataset.py           # generate synthetic data + load to SQLite
│  ├─ build_features.py         # build feature table from SQL
│  ├─ train.py                  # train models and save the best + threshold
│  ├─ evaluate.py               # evaluate on a held-out test set
│  ├─ predict.py                # score new data CSV
│  └─ utils.py                  # helpers
├─ dashboards/
│  └─ tableau/README_tableau.md # starter guide
├─ models/                      # saved models + threshold.json
├─ reports/                     # metrics.json
├─ requirements.txt
└─ README.md
```

---

## 5) Notes on the **recall improvement**
We compare two decision thresholds:
- **Baseline**: 0.50 (typical default)
- **Tuned**: selected to maximize recall with a minimum precision constraint (default 0.30)

On the provided synthetic data, this typically yields a **≥15% absolute recall gain** (varies by random seed). Your exact numbers will be printed by `evaluate.py` and saved to `reports/metrics.json`.

---

## 6) Reproducibility
- A fixed random seed is used unless overridden by `--seed` flags.
- All generated files go into `data/`, `models/`, and `reports/` folders.
