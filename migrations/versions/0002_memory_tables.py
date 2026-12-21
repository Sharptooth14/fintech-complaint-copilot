"""Long-term memory tables on pgvector.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-21
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE memory_episodic (
      id           BIGSERIAL PRIMARY KEY,
      case_id      TEXT UNIQUE REFERENCES cases,
      customer_id  TEXT,                  -- for erasure only, never returned to the model
      product      TEXT,
      issue        TEXT,
      summary      TEXT NOT NULL,         -- max 120 words, redacted
      outcome      TEXT NOT NULL CHECK (outcome IN
                     ('refund_full', 'refund_partial', 'denied', 'escalated')),
      embedding    VECTOR(384) NOT NULL,
      created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
      expires_at   TIMESTAMPTZ NOT NULL
    );
    CREATE INDEX ix_memory_episodic_embedding
      ON memory_episodic USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX ix_memory_episodic_customer ON memory_episodic (customer_id);

    CREATE TABLE memory_semantic (
      id            BIGSERIAL PRIMARY KEY,
      analyst_id    TEXT NOT NULL,
      kind          TEXT NOT NULL CHECK (kind IN ('preference', 'style', 'rule')),
      fact          TEXT NOT NULL,
      embedding     VECTOR(384) NOT NULL,
      support_count INT NOT NULL DEFAULT 1,
      source_cases  TEXT[] NOT NULL DEFAULT '{}',
      last_used_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
      expires_at    TIMESTAMPTZ NOT NULL
    );
    CREATE INDEX ix_memory_semantic_analyst ON memory_semantic (analyst_id);
    """)


def downgrade() -> None:
    op.execute("DROP TABLE memory_semantic; DROP TABLE memory_episodic;")
