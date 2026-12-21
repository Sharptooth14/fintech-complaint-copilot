"""Case results from the agent, and a schema for ADK's session tables.

`adk`: DatabaseSessionService runs `create_all` for its own tables (sessions, events,
app_states, user_states, adk_internal_metadata); keeping them in their own schema means they can
never collide with the application tables (docs/adk_notes.md).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-21
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    CREATE SCHEMA IF NOT EXISTS adk;

    ALTER TABLE cases
      ADD COLUMN analyst_id                TEXT,
      ADD COLUMN findings                  JSONB,
      ADD COLUMN postchecks                JSONB,
      ADD COLUMN metrics                   JSONB,
      ADD COLUMN requires_senior_approval  BOOLEAN NOT NULL DEFAULT false,
      ADD COLUMN requires_manager_approval BOOLEAN NOT NULL DEFAULT false,
      ADD COLUMN failure_reason            TEXT,
      ADD COLUMN updated_at                TIMESTAMPTZ NOT NULL DEFAULT now();
    CREATE INDEX ix_cases_status ON cases (status, created_at);
    """)


def downgrade() -> None:
    op.execute("""
    DROP INDEX ix_cases_status;
    ALTER TABLE cases
      DROP COLUMN analyst_id, DROP COLUMN findings, DROP COLUMN postchecks, DROP COLUMN metrics,
      DROP COLUMN requires_senior_approval, DROP COLUMN requires_manager_approval,
      DROP COLUMN failure_reason, DROP COLUMN updated_at;
    DROP SCHEMA adk CASCADE;
    """)
