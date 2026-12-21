import re
from datetime import UTC, date, datetime
from decimal import Decimal

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from mcp_server import queries
from mcp_server.errors import ErrorCode, ToolError
from mcp_server.queries import (
    NAMED_QUERIES,
    TransactionQueries,
    bind_params,
    resolve,
    shape_rows,
    shape_value,
)
from mcp_server.schemas import QueryTransactionsInput

AS_OF = datetime(2026, 12, 15, 12, tzinfo=UTC)
PLACEHOLDER = re.compile(r"%\((\w+)\)s")


def q(**kw):
    return QueryTransactionsInput.model_validate(kw)


# --- SQL templates: no value is ever interpolated ------------------------------------------


def _all_templates():
    return [s for nq in NAMED_QUERIES.values() for s in nq.statements]


def test_registry_matches_schema_enum():
    from typing import get_args

    from mcp_server.schemas import QueryName

    assert set(NAMED_QUERIES) == set(get_args(QueryName))


@pytest.mark.parametrize("sql", _all_templates())
def test_templates_are_static_and_parameterized(sql):
    # Only named psycopg placeholders; no %s, no format braces, no quotes around values.
    stripped = PLACEHOLDER.sub("", sql)
    assert "%" not in stripped
    assert "{" not in sql and "}" not in sql
    assert "'" not in sql and '"' not in sql
    assert ";" not in sql
    # Read-only, over masked views only.
    assert sql.lstrip().upper().startswith("SELECT")
    tables = re.findall(r"\bFROM\s+(\w+)", sql, flags=re.I)
    assert tables and all(t.startswith("v_") for t in tables)
    # Every placeholder is bound by bind_params.
    bound = bind_params(q(query_name="recent_transactions", customer_id="CUST-000001"), AS_OF)
    assert set(PLACEHOLDER.findall(sql)) <= set(bound)


def test_templates_are_module_constants():
    # The registry holds the exact constant objects, so nothing builds SQL at call time.
    assert NAMED_QUERIES["recent_transactions"].statements == (queries.RECENT_TRANSACTIONS,)
    assert NAMED_QUERIES["customer_profile"].statements == (
        queries.CUSTOMER_PROFILE,
        queries.CUSTOMER_ACCOUNTS,
    )


def test_hostile_values_go_only_to_params():
    args = q(query_name="transaction_by_id", txn_id="TXN-ABCDEF0123")
    params = bind_params(args, AS_OF)
    assert params["txn_id"] == "TXN-ABCDEF0123" and params["as_of"] == AS_OF
    assert "TXN-ABCDEF0123" not in queries.TRANSACTION_BY_ID


# --- cross-field validation ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "missing"),
    [
        ({"query_name": "recent_transactions"}, "customer_id"),
        ({"query_name": "disputes_for_customer"}, "customer_id"),
        ({"query_name": "customer_profile"}, "customer_id"),
        ({"query_name": "transaction_by_id", "customer_id": "CUST-000001"}, "txn_id"),
    ],
)
def test_resolve_required_ids(kw, missing):
    with pytest.raises(ToolError) as info:
        resolve(q(**kw))
    assert info.value.code is ErrorCode.MISSING_PARAMETER
    assert info.value.message.startswith(missing)


def test_resolve_ok():
    assert resolve(q(query_name="transaction_by_id", txn_id="TXN-ABCDEF0123")).needs_txn


def test_resolve_unknown_registry_entry(monkeypatch):
    monkeypatch.setattr(queries, "NAMED_QUERIES", {})
    with pytest.raises(ToolError) as info:
        resolve(q(query_name="customer_profile", customer_id="CUST-000001"))
    assert info.value.code is ErrorCode.UNKNOWN_QUERY


# --- row shaping -------------------------------------------------------------------------------


def test_shape_value():
    assert shape_value(Decimal("423.02")) == "423.02"
    assert shape_value(datetime(2026, 12, 1, 22, tzinfo=UTC)) == "2026-12-01T22:00:00+00:00"
    assert shape_value(date(2026, 1, 2)) == "2026-01-02"
    assert shape_value(None) is None
    assert shape_value(7) == 7 and shape_value(True) is True
    long = shape_value("x" * 5000)
    assert isinstance(long, str) and len(long) == 1200 and long.endswith("…")


def test_shape_rows_adds_extra_first():
    rows = shape_rows([{"a": Decimal("1.50")}], record="account")
    assert rows == [{"record": "account", "a": "1.50"}]


# --- TransactionQueries.run with a fake pool -----------------------------------------------


class FakeCursor:
    def __init__(self, results, executed):
        self.results, self.executed = results, executed

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql, params):
        self.executed.append((sql, params))
        if isinstance(self.results[0], Exception):
            raise self.results.pop(0)

    async def fetchall(self):
        return self.results.pop(0)


class FakeConn:
    def __init__(self, results, executed):
        self.results, self.executed = results, executed

    def cursor(self, row_factory=None):
        return FakeCursor(self.results, self.executed)


class FakePool:
    def __init__(self, results=None, error=None):
        self.results = list(results or [])
        self.executed = []
        self.error = error

    def connection(self, timeout=None):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                if pool.error:
                    raise pool.error
                return FakeConn(pool.results, pool.executed)

            async def __aexit__(self, *exc):
                return False

        return _Ctx()


def txn(txn_id, customer="CUST-000001", related=None):
    return {
        "txn_id": txn_id,
        "customer_id": customer,
        "amount_usd": Decimal("10.00"),
        "ts": datetime(2026, 12, 1, tzinfo=UTC),
        "related_txn_id": related,
    }


@pytest.mark.anyio
async def test_run_recent_transactions_binds_params():
    pool = FakePool([[txn("TXN-0000000001")]])
    out = await TransactionQueries(pool, AS_OF).run(
        q(query_name="recent_transactions", customer_id="CUST-000001", days=7)
    )
    assert out.row_count == 1 and out.rows[0]["amount_usd"] == "10.00"
    sql, params = pool.executed[0]
    assert sql is queries.RECENT_TRANSACTIONS
    assert params["days"] == 7 and params["as_of"] == AS_OF


@pytest.mark.anyio
async def test_run_transaction_by_id_with_reversal():
    rows = [txn("TXN-0000000001"), txn("TXN-0000000002", related="TXN-0000000001")]
    out = await TransactionQueries(FakePool([rows]), AS_OF).run(
        q(query_name="transaction_by_id", txn_id="TXN-0000000001")
    )
    assert out.row_count == 2


@pytest.mark.anyio
async def test_run_transaction_by_id_drops_rows_of_other_customers():
    rows = [txn("TXN-0000000001"), txn("TXN-0000000003", customer="CUST-000002")]
    out = await TransactionQueries(FakePool([rows]), AS_OF).run(
        q(query_name="transaction_by_id", txn_id="TXN-0000000001")
    )
    assert [r["txn_id"] for r in out.rows] == ["TXN-0000000001"]


@pytest.mark.anyio
@pytest.mark.parametrize("customer", [None, "CUST-000009"])
async def test_run_transaction_by_id_not_found(customer):
    results = [[]] if customer is None else [[txn("TXN-0000000001")]]
    with pytest.raises(ToolError) as info:
        await TransactionQueries(FakePool(results), AS_OF).run(
            q(query_name="transaction_by_id", txn_id="TXN-0000000001", customer_id=customer)
        )
    assert info.value.code is ErrorCode.NOT_FOUND


@pytest.mark.anyio
async def test_run_customer_profile():
    profile = [{"customer_id": "CUST-000001", "city": "X", "state": "UT"}]
    accounts = [{"product": "credit_card", "account_last4": "1234", "status": "active"}]
    out = await TransactionQueries(FakePool([profile, accounts]), AS_OF).run(
        q(query_name="customer_profile", customer_id="CUST-000001")
    )
    assert [r["record"] for r in out.rows] == ["profile", "account"]


@pytest.mark.anyio
async def test_run_customer_profile_not_found():
    with pytest.raises(ToolError) as info:
        await TransactionQueries(FakePool([[], []]), AS_OF).run(
            q(query_name="customer_profile", customer_id="CUST-000001")
        )
    assert info.value.code is ErrorCode.NOT_FOUND


@pytest.mark.anyio
async def test_run_disputes_empty_is_not_an_error():
    out = await TransactionQueries(FakePool([[]]), AS_OF).run(
        q(query_name="disputes_for_customer", customer_id="CUST-000001")
    )
    assert out.row_count == 0 and out.rows == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("pool", "code"),
    [
        (FakePool([psycopg.errors.QueryCanceled("statement timeout")]), ErrorCode.TIMEOUT),
        (FakePool(error=PoolTimeout("no connection")), ErrorCode.BACKEND_UNAVAILABLE),
        (FakePool(error=psycopg.OperationalError("down")), ErrorCode.BACKEND_UNAVAILABLE),
    ],
)
async def test_run_maps_db_errors(pool, code):
    with pytest.raises(ToolError) as info:
        await TransactionQueries(pool, AS_OF).run(
            q(query_name="disputes_for_customer", customer_id="CUST-000001")
        )
    assert info.value.code is code
