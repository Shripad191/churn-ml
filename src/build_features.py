import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/churn.db")
FEATURE_CSV = Path("data/feature_table.csv")

def main():
    con = sqlite3.connect(DB_PATH)
    with open("sql/queries.sql","r",encoding="utf-8") as f:
        query = f.read()
    df = pd.read_sql_query(query, con)
    con.close()

    # Simple post-processing
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["customer_age_days"] = (pd.Timestamp.today().normalize() - df["signup_date"]).dt.days

    # Select final columns
    keep = [
        "customer_id","age","region","contract_type","payment_method","is_promo",
        "txn_count","total_amount","avg_amount","success_txn_count",
        "days_since_last_txn","login_count_90d","days_since_last_login",
        "tickets_90d","ticket_resolution_rate",
        "customer_age_days","churned"
    ]
    df = df[keep].fillna(0)
    FEATURE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURE_CSV, index=False)
    print(f"Feature table saved to {FEATURE_CSV} with shape {df.shape}")

if __name__ == "__main__":
    main()
