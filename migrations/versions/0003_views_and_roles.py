"""Masked views and least-privilege roles for the MCP server.

copilot_ro    SELECT on the four v_* views only (no base tables), 2 s statement timeout.
copilot_audit INSERT on audit_log only.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-21
"""

import os

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _create_role(name: str, password: str) -> str:
    return f"""
    DO $$ BEGIN
      IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{name}') THEN
        CREATE ROLE {name} LOGIN PASSWORD {_lit(password)};
      ELSE
        ALTER ROLE {name} LOGIN PASSWORD {_lit(password)};
      END IF;
    END $$;
    """


def upgrade() -> None:
    op.execute("""
    CREATE VIEW v_customer_profile AS
      SELECT customer_id, city, state, kyc_tier, created_at FROM customers;

    CREATE VIEW v_accounts AS
      SELECT account_id, customer_id, product, account_last4, status, opened_at FROM accounts;

    CREATE VIEW v_transactions AS
      SELECT t.txn_id, t.account_id, a.customer_id, a.product, a.account_last4,
             t.ts, t.amount_usd, t.direction, t.merchant, t.channel, t.status,
             t.description, t.related_txn_id
      FROM transactions t JOIN accounts a USING (account_id);

    CREATE VIEW v_disputes AS
      SELECT d.dispute_id, d.txn_id, a.customer_id, a.product, a.account_last4,
             t.amount_usd, t.merchant, d.opened_at, d.reason, d.state, d.resolved_at
      FROM disputes d
      JOIN transactions t USING (txn_id)
      JOIN accounts a USING (account_id);
    """)

    op.execute(_create_role("copilot_ro", os.environ.get("COPILOT_RO_PASSWORD", "copilot_ro")))
    op.execute(
        _create_role("copilot_audit", os.environ.get("COPILOT_AUDIT_PASSWORD", "copilot_audit"))
    )
    op.execute("""
    GRANT USAGE ON SCHEMA public TO copilot_ro, copilot_audit;
    GRANT SELECT ON v_customer_profile, v_accounts, v_transactions, v_disputes TO copilot_ro;
    ALTER ROLE copilot_ro SET statement_timeout = '2s';
    ALTER ROLE copilot_ro SET default_transaction_read_only = on;

    GRANT INSERT ON audit_log TO copilot_audit;
    GRANT USAGE ON SEQUENCE audit_log_id_seq TO copilot_audit;
    ALTER ROLE copilot_audit SET statement_timeout = '2s';
    """)


def downgrade() -> None:
    op.execute("""
    DROP VIEW v_disputes, v_transactions, v_accounts, v_customer_profile;
    REVOKE ALL ON audit_log FROM copilot_audit;
    REVOKE ALL ON SEQUENCE audit_log_id_seq FROM copilot_audit;
    REVOKE USAGE ON SCHEMA public FROM copilot_ro, copilot_audit;
    DROP ROLE copilot_ro;
    DROP ROLE copilot_audit;
    """)
