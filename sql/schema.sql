-- Raw tables
DROP TABLE IF EXISTS customers;
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    signup_date TEXT,
    age INTEGER,
    region TEXT,
    contract_type TEXT,
    payment_method TEXT,
    is_promo INTEGER
);

DROP TABLE IF EXISTS transactions;
CREATE TABLE transactions (
    txn_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    txn_date TEXT,
    amount REAL,
    success INTEGER,
    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
);

DROP TABLE IF EXISTS logins;
CREATE TABLE logins (
    login_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    login_date TEXT,
    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
);

DROP TABLE IF EXISTS support_tickets;
CREATE TABLE support_tickets (
    ticket_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    ticket_date TEXT,
    resolved INTEGER,
    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
);

DROP TABLE IF EXISTS churn_labels;
CREATE TABLE churn_labels (
    customer_id INTEGER PRIMARY KEY,
    churned INTEGER,         -- 1 if churned in next period
    churn_date TEXT
);
