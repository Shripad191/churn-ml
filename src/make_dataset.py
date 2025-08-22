import os
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import random
import argparse

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "churn.db"

REGIONS = ["North", "South", "East", "West"]
CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENTS = ["Credit card", "Bank transfer", "UPI", "Cash"]
SEED = 42

def rng_choice(rng, a):
    return a[rng.integers(0, len(a))]

def generate_customers(n_customers=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    today = datetime.today().date()

    customers = []
    for cid in range(1, n_customers + 1):
        signup_delta = rng.integers(30, 365*3)  # signed up 1m to 3y ago
        signup_date = today - timedelta(days=int(signup_delta))
        age = int(rng.normal(35, 10))
        region = rng_choice(rng, REGIONS)
        contract_type = rng_choice(rng, CONTRACTS)
        payment_method = rng_choice(rng, PAYMENTS)
        is_promo = int(rng.random() < 0.25)

        customers.append([cid, signup_date.isoformat(), age, region, contract_type, payment_method, is_promo])
    df = pd.DataFrame(customers, columns=["customer_id","signup_date","age","region","contract_type","payment_method","is_promo"])
    return df

def generate_transactions(customers, avg_txn_per_cust=12, seed=SEED):
    rng = np.random.default_rng(seed+1)
    today = datetime.today().date()
    rows = []
    txn_id = 1
    for _, c in customers.iterrows():
        n = max(0, int(rng.poisson(avg_txn_per_cust)))
        # more txns for month-to-month
        if c["contract_type"] == "Month-to-month":
            n += int(rng.poisson(3))
        for _ in range(n):
            days_ago = int(rng.integers(1, 365))
            date = today - timedelta(days=days_ago)
            amount = float(max(5, rng.normal(50, 20)))
            success = int(rng.random() < 0.95)
            rows.append([txn_id, c["customer_id"], date.isoformat(), amount, success])
            txn_id += 1
    return pd.DataFrame(rows, columns=["txn_id","customer_id","txn_date","amount","success"])

def generate_logins(customers, avg_logins_90d=20, seed=SEED):
    rng = np.random.default_rng(seed+2)
    today = datetime.today().date()
    rows = []
    lid = 1
    for _, c in customers.iterrows():
        n = max(0, int(rng.poisson(avg_logins_90d)))
        for _ in range(n):
            days_ago = int(rng.integers(1, 90))
            date = today - timedelta(days=days_ago)
            rows.append([lid, c["customer_id"], date.isoformat()])
            lid += 1
    return pd.DataFrame(rows, columns=["login_id","customer_id","login_date"])

def generate_support_tickets(customers, avg_tickets_90d=0.6, seed=SEED):
    rng = np.random.default_rng(seed+3)
    today = datetime.today().date()
    rows = []
    tid = 1
    for _, c in customers.iterrows():
        n = max(0, int(rng.poisson(avg_tickets_90d)))
        for _ in range(n):
            days_ago = int(rng.integers(1, 90))
            date = today - timedelta(days=days_ago)
            resolved = int(rng.random() < 0.85)
            rows.append([tid, c["customer_id"], date.isoformat(), resolved])
            tid += 1
    return pd.DataFrame(rows, columns=["ticket_id","customer_id","ticket_date","resolved"])

def generate_churn_labels(customers, txns, logins, tickets, seed=SEED):
    rng = np.random.default_rng(seed+4)
    today = datetime.today().date()
    # basic heuristic to induce churn signal
    last_txn = txns.groupby("customer_id")["txn_date"].max().rename("last_txn_date")
    last_login = logins.groupby("customer_id")["login_date"].max().rename("last_login_date")
    tickets_90d = tickets.groupby("customer_id")["ticket_id"].count().rename("tickets_90d")

    df = customers.set_index("customer_id").copy()
    df = df.join(last_txn).join(last_login).join(tickets_90d)
    df["tickets_90d"] = df["tickets_90d"].fillna(0)

    def days_since(date_str):
        if isinstance(date_str, str):
            d = datetime.fromisoformat(date_str).date()
            return (today - d).days
        return 9999

    df["days_since_last_txn"] = df["last_txn_date"].apply(days_since)
    df["days_since_last_login"] = df["last_login_date"].apply(days_since)

    # churn probability from a logistic-like rule
    base = 0.10
    base += (df["contract_type"] == "Month-to-month").astype(float) * 0.10
    base += (df["payment_method"] == "Cash").astype(float) * 0.05
    base += (df["days_since_last_txn"] > 60).astype(float) * 0.20
    base += (df["days_since_last_login"] > 45).astype(float) * 0.15
    base += (df["tickets_90d"] >= 2).astype(float) * 0.10
    base -= (df["is_promo"] == 1).astype(float) * 0.05
    base = np.clip(base, 0.02, 0.95)

    churned = (rng.random(len(df)) < base).astype(int)
    labels = pd.DataFrame({
        "customer_id": df.index,
        "churned": churned,
        "churn_date": [today.isoformat()]*len(df)
    })
    return labels

def to_sqlite(customers, transactions, logins, tickets, labels):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save raw CSVs too
    customers.to_csv(RAW_DIR / "customers.csv", index=False)
    transactions.to_csv(RAW_DIR / "transactions.csv", index=False)
    logins.to_csv(RAW_DIR / "logins.csv", index=False)
    tickets.to_csv(RAW_DIR / "support_tickets.csv", index=False)
    labels.to_csv(RAW_DIR / "churn_labels.csv", index=False)

    # Build SQLite
    import sqlite3, pathlib
    db = sqlite3.connect(DB_PATH)
    with open("sql/schema.sql","r",encoding="utf-8") as f:
        db.executescript(f.read())
    customers.to_sql("customers", db, if_exists="append", index=False)
    transactions.to_sql("transactions", db, if_exists="append", index=False)
    logins.to_sql("logins", db, if_exists="append", index=False)
    tickets.to_sql("support_tickets", db, if_exists="append", index=False)
    labels.to_sql("churn_labels", db, if_exists="append", index=False)
    db.commit()
    db.close()
    print(f"SQLite database created at {DB_PATH} and raw CSVs saved in {RAW_DIR}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_customers", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    customers = generate_customers(args.n_customers, seed=args.seed)
    txns = generate_transactions(customers, seed=args.seed)
    logins = generate_logins(customers, seed=args.seed)
    tickets = generate_support_tickets(customers, seed=args.seed)
    labels = generate_churn_labels(customers, txns, logins, tickets, seed=args.seed)

    to_sqlite(customers, txns, logins, tickets, labels)

if __name__ == "__main__":
    main()
