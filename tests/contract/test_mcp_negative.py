"""P2.11 negative tests and P2.12 audit tests, against the running server."""

import pytest

from tests.contract.conftest import mcp_client, scenario

pytestmark = pytest.mark.anyio

SQL = "CUST-000001'; DROP TABLE transactions; --"
GOOD_CUSTOMER = scenario("failed_transfer_not_reversed")["customer_id"]


def snapshot(conn):
    """Row counts and a cheap content fingerprint of every base table the tools can reach."""
    out = {}
    for table in ("customers", "accounts", "transactions", "disputes"):
        out[table] = conn.execute(
            f"SELECT count(*), md5(string_agg(t::text, ',' ORDER BY t::text)) FROM {table} t"
        ).fetchone()
    return out


NEGATIVE_CASES = [
    ("query_transactions", {"query_name": "recent_transactions"}, "MISSING_PARAMETER"),
    ("query_transactions", {"query_name": "customer_profile"}, "MISSING_PARAMETER"),
    ("query_transactions", {"query_name": "transaction_by_id"}, "MISSING_PARAMETER"),
    ("query_transactions", {}, "MISSING_PARAMETER"),
    ("query_transactions", {"query_name": "delete_customer"}, "UNKNOWN_QUERY"),
    ("query_transactions", {"query_name": "SELECT * FROM customers"}, "UNKNOWN_QUERY"),
    ("search_policies", {"query": "late fee", "top_k": 50}, "INVALID_ARGUMENT"),
    ("search_policies", {"query": "late fee", "top_k": "five"}, "INVALID_ARGUMENT"),
    ("search_policies", {"query": "late fee", "product": "mortgage"}, "INVALID_ARGUMENT"),
    ("search_policies", {"query": ""}, "INVALID_ARGUMENT"),
    ("search_policies", {"query": "   "}, "INVALID_ARGUMENT"),
    ("search_policies", {}, "MISSING_PARAMETER"),
    (
        "query_transactions",
        {"query_name": "recent_transactions", "customer_id": GOOD_CUSTOMER, "days": 0},
        "INVALID_ARGUMENT",
    ),
    (
        "query_transactions",
        {"query_name": "recent_transactions", "customer_id": GOOD_CUSTOMER, "days": 181},
        "INVALID_ARGUMENT",
    ),
    (
        "query_transactions",
        {"query_name": "recent_transactions", "customer_id": GOOD_CUSTOMER, "limit": 500},
        "INVALID_ARGUMENT",
    ),
    (
        "query_transactions",
        {"query_name": "recent_transactions", "customer_id": "CUST-12"},
        "INVALID_ARGUMENT",
    ),
    (
        "query_transactions",
        {"query_name": "transaction_by_id", "txn_id": "TXN-zzzz"},
        "INVALID_ARGUMENT",
    ),
    (
        "query_transactions",
        {"query_name": "recent_transactions", "customer_id": SQL},
        "INVALID_ARGUMENT",
    ),
    (
        "query_transactions",
        {"query_name": "transaction_by_id", "txn_id": "TXN-0000000000"},
        "NOT_FOUND",
    ),
    (
        "query_transactions",
        {"query_name": "customer_profile", "customer_id": "CUST-999999"},
        "NOT_FOUND",
    ),
]


@pytest.mark.parametrize(("tool", "args", "code"), NEGATIVE_CASES)
async def test_negative(mcp_url, owner, tool, args, code):
    before = snapshot(owner)
    async with mcp_client(mcp_url) as client:
        result = await client.call_tool(tool, args)
    assert result.is_error
    assert result.structured_content["error_code"] == code
    assert "DROP" not in result.structured_content["message"]
    assert snapshot(owner) == before


async def test_customer_mismatch_looks_like_not_found(mcp_url):
    s = scenario("failed_transfer_not_reversed")
    other = scenario("duplicate_card_charge")["customer_id"]
    async with mcp_client(mcp_url) as client:
        result = await client.call_tool(
            "query_transactions",
            {"query_name": "transaction_by_id", "txn_id": s["txn_ids"][0], "customer_id": other},
        )
    assert result.structured_content["error_code"] == "NOT_FOUND"


async def test_sql_text_as_search_query_is_just_text(mcp_url, owner):
    before = snapshot(owner)
    async with mcp_client(mcp_url) as client:
        result = await client.call_tool("search_policies", {"query": SQL})
    assert not result.is_error  # a search string, never SQL
    assert snapshot(owner) == before


# --- P2.12 audit ------------------------------------------------------------------------------


def audit_rows(owner, case_id):
    return owner.execute(
        "SELECT actor, action, detail FROM audit_log WHERE case_id = %s ORDER BY id", (case_id,)
    ).fetchall()


async def test_audit_one_row_per_call_with_header(mcp_url, owner, case_id):
    s = scenario("failed_transfer_not_reversed")
    async with mcp_client(mcp_url, headers={"X-Case-Id": case_id}) as client:
        result = await client.call_tool(
            "query_transactions",
            # The header wins over a model-supplied case_id.
            {"query_name": "recent_transactions", "customer_id": s["customer_id"], "case_id": "X"},
        )
    rows = audit_rows(owner, case_id)
    assert len(rows) == 1
    actor, action, detail = rows[0]
    assert (actor, action) == ("mcp:copilot-tools", "tool_call")
    assert detail["tool"] == "query_transactions"
    assert detail["row_count"] == result.structured_content["row_count"]
    assert detail["error_code"] is None and detail["latency_ms"] >= 0
    assert "case_id" not in detail["args"]
    assert audit_rows(owner, "X") == []


async def test_audit_from_argument_and_on_error(mcp_url, owner, case_id):
    async with mcp_client(mcp_url) as client:
        await client.call_tool("search_policies", {"query": "late fee", "case_id": case_id})
        await client.call_tool("search_policies", {"query": "x", "top_k": 99, "case_id": case_id})
    rows = audit_rows(owner, case_id)
    assert [r[2]["error_code"] for r in rows] == [None, "INVALID_ARGUMENT"]
    assert rows[0][2]["row_count"] == 5 and rows[1][2]["row_count"] is None
