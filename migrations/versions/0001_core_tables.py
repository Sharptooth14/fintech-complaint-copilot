"""Core tables: customers, accounts, transactions, disputes, cases, audit_log.

Revision ID: 0001
Revises:
Create Date: 2026-12-21
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    CREATE TABLE customers (
      customer_id   TEXT PRIMARY KEY CHECK (customer_id ~ '^CUST-[0-9]{6}$'),
      full_name     TEXT NOT NULL,
      city          TEXT,
      state         CHAR(2),
      kyc_tier      TEXT CHECK (kyc_tier IN ('min', 'full')),
      created_at    TIMESTAMPTZ NOT NULL
    );

    CREATE TABLE accounts (
      account_id    TEXT PRIMARY KEY,
      customer_id   TEXT NOT NULL REFERENCES customers,
      product       TEXT NOT NULL CHECK (product IN
                      ('credit_card', 'checking_savings', 'money_transfer', 'consumer_loan')),
      account_last4 CHAR(4) NOT NULL,
      status        TEXT NOT NULL CHECK (status IN ('active', 'closed', 'frozen')),
      opened_at     TIMESTAMPTZ NOT NULL
    );
    CREATE INDEX ix_accounts_customer ON accounts (customer_id);

    CREATE TABLE transactions (
      txn_id         TEXT PRIMARY KEY CHECK (txn_id ~ '^TXN-[0-9A-F]{10}$'),
      account_id     TEXT NOT NULL REFERENCES accounts,
      ts             TIMESTAMPTZ NOT NULL,
      amount_usd     NUMERIC(12, 2) NOT NULL CHECK (amount_usd > 0),
      direction      TEXT NOT NULL CHECK (direction IN ('debit', 'credit')),
      merchant       TEXT,
      channel        TEXT NOT NULL CHECK (channel IN ('card', 'ach', 'p2p', 'atm', 'online', 'fee')),
      status         TEXT NOT NULL CHECK (status IN ('success', 'failed', 'reversed', 'pending')),
      description    TEXT,
      related_txn_id TEXT REFERENCES transactions
    );
    CREATE INDEX ix_transactions_account_ts ON transactions (account_id, ts DESC);

    CREATE TABLE disputes (
      dispute_id    TEXT PRIMARY KEY,
      txn_id        TEXT NOT NULL REFERENCES transactions,
      opened_at     TIMESTAMPTZ NOT NULL,
      reason        TEXT NOT NULL,
      state         TEXT NOT NULL CHECK (state IN ('open', 'resolved_refund', 'resolved_denied')),
      resolved_at   TIMESTAMPTZ
    );
    CREATE INDEX ix_disputes_txn ON disputes (txn_id);

    CREATE TABLE cases (
      case_id            TEXT PRIMARY KEY,
      customer_id        TEXT,
      complaint_redacted TEXT NOT NULL,
      triage             JSONB,
      draft              JSONB,
      status             TEXT NOT NULL CHECK (status IN
                           ('processing', 'pending_review', 'approved', 'edited', 'rejected', 'failed')),
      final_text         TEXT,
      decided_by         TEXT,
      decided_at         TIMESTAMPTZ,
      created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
    );

    CREATE TABLE audit_log (
      id       BIGSERIAL PRIMARY KEY,
      ts       TIMESTAMPTZ NOT NULL DEFAULT now(),
      case_id  TEXT,
      actor    TEXT NOT NULL,
      action   TEXT NOT NULL,
      detail   JSONB
    );
    CREATE INDEX ix_audit_log_case ON audit_log (case_id, ts);
    """)


def downgrade() -> None:
    op.execute("""
    DROP TABLE audit_log;
    DROP TABLE cases;
    DROP TABLE disputes;
    DROP TABLE transactions;
    DROP TABLE accounts;
    DROP TABLE customers;
    """)
