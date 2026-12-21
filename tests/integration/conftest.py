import psycopg
import pytest

from common.config import get_settings
from common.db import connect


def _reachable() -> bool:
    try:
        with connect(get_settings().database_url, connect_timeout=2):
            return True
    except psycopg.OperationalError:
        return False


def pytest_collection_modifyitems(config, items):
    if not _reachable():
        skip = pytest.mark.skip(reason="Postgres not reachable (start docker compose)")
        for item in items:
            item.add_marker(skip)


@pytest.fixture
def owner():
    with connect(get_settings().database_url, autocommit=True) as conn:
        yield conn


@pytest.fixture
def ro():
    with connect(get_settings().mcp_database_url, autocommit=True) as conn:
        yield conn


@pytest.fixture
def audit():
    with connect(get_settings().audit_database_url, autocommit=True) as conn:
        yield conn
