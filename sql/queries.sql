-- Feature engineering with SQL Common Table Expressions

-- Recency, Frequency, Monetary (RFM) from transactions
WITH txn_agg AS (
  SELECT
    t.customer_id,
    MAX(date(t.txn_date)) AS last_txn_date,
    COUNT(*) AS txn_count,
    SUM(t.amount) AS total_amount,
    AVG(t.amount) AS avg_amount,
    SUM(CASE WHEN t.success=1 THEN 1 ELSE 0 END) AS success_txn_count
  FROM transactions t
  GROUP BY t.customer_id
),
login_agg AS (
  SELECT
    l.customer_id,
    MAX(date(l.login_date)) AS last_login_date,
    COUNT(*) AS login_count_90d
  FROM logins l
  WHERE date(l.login_date) >= date('now', '-90 day')
  GROUP BY l.customer_id
),
support_agg AS (
  SELECT
    s.customer_id,
    COUNT(*) AS tickets_90d,
    AVG(s.resolved) AS ticket_resolution_rate
  FROM support_tickets s
  WHERE date(s.ticket_date) >= date('now', '-90 day')
  GROUP BY s.customer_id
)
SELECT
  c.customer_id,
  c.signup_date,
  c.age,
  c.region,
  c.contract_type,
  c.payment_method,
  c.is_promo,
  -- TXN features
  COALESCE(txn_agg.txn_count, 0) AS txn_count,
  COALESCE(txn_agg.total_amount, 0.0) AS total_amount,
  COALESCE(txn_agg.avg_amount, 0.0) AS avg_amount,
  COALESCE(txn_agg.success_txn_count, 0) AS success_txn_count,
  -- Recency
  CAST((julianday('now') - julianday(COALESCE(txn_agg.last_txn_date, c.signup_date))) AS INT) AS days_since_last_txn,
  -- Logins
  COALESCE(login_agg.login_count_90d, 0) AS login_count_90d,
  CAST((julianday('now') - julianday(COALESCE(login_agg.last_login_date, c.signup_date))) AS INT) AS days_since_last_login,
  -- Support
  COALESCE(support_agg.tickets_90d, 0) AS tickets_90d,
  COALESCE(support_agg.ticket_resolution_rate, 0.0) AS ticket_resolution_rate,
  -- Label
  cl.churned
FROM customers c
LEFT JOIN txn_agg ON txn_agg.customer_id = c.customer_id
LEFT JOIN login_agg ON login_agg.customer_id = c.customer_id
LEFT JOIN support_agg ON support_agg.customer_id = c.customer_id
LEFT JOIN churn_labels cl ON cl.customer_id = c.customer_id;
