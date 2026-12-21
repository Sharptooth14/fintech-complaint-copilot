"""Small database helpers shared by scripts, the MCP server and the API."""

import psycopg


def psycopg_dsn(sqlalchemy_url: str) -> str:
    """Turn a SQLAlchemy URL (postgresql+psycopg://...) into a libpq DSN."""
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


def connect(sqlalchemy_url: str, **kwargs: object) -> psycopg.Connection[tuple[object, ...]]:
    return psycopg.connect(psycopg_dsn(sqlalchemy_url), **kwargs)  # type: ignore[arg-type]
