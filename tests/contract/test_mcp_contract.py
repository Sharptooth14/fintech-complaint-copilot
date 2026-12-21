"""P2.10: both tools over streamable HTTP, every response validated against the output schemas."""

import jsonschema
import pytest

from tests.contract.conftest import mcp_client, scenario

pytestmark = pytest.mark.anyio


async def _tools(client):
    return {t.name: t for t in (await client.list_tools()).tools}


async def call_ok(client, name, args):
    tools = await _tools(client)
    result = await client.call_tool(name, args)
    assert not result.is_error, result.structured_content
    jsonschema.validate(result.structured_content, tools[name].output_schema)
    return result.structured_content


async def test_lists_exactly_two_tools(mcp_url, mode):
    async with mcp_client(mcp_url, mode=mode) as client:
        tools = await _tools(client)
    assert sorted(tools) == ["query_transactions", "search_policies"]
    for tool in tools.values():
        assert tool.annotations.read_only_hint is True
        assert tool.input_schema["type"] == "object"
        assert tool.output_schema is not None
        jsonschema.Draft202012Validator.check_schema(tool.input_schema)


async def test_search_policies(mcp_url, mode):
    async with mcp_client(mcp_url, mode=mode) as client:
        out = await call_ok(
            client,
            "search_policies",
            {"query": "P2P transfer failed but money was debited and never returned", "top_k": 3},
        )
    assert 1 <= len(out["results"]) <= 3
    for hit in out["results"]:
        assert hit["chunk_id"] and hit["source_url"] and len(hit["text"]) <= 1200


async def test_search_policies_filters(mcp_url):
    async with mcp_client(mcp_url) as client:
        regs = await call_ok(
            client, "search_policies", {"query": "billing error notice", "source": "cfpb_reg"}
        )
        internal = await call_ok(
            client,
            "search_policies",
            {"query": "billing error notice", "source": "internal_policy", "top_k": 10},
        )
    assert all(h["chunk_id"].startswith("cfr-") for h in regs["results"])
    assert all(h["chunk_id"].startswith("ip-") for h in internal["results"])


async def test_search_policies_product_filter(mcp_url):
    async with mcp_client(mcp_url) as client:
        out = await call_ok(
            client,
            "search_policies",
            {"query": "collector called me at work", "product": "debt_collection", "top_k": 10},
        )
    # Every debt_collection document is FDCPA (cfr-1006.*) or an internal policy.
    assert out["results"]
    assert all(h["chunk_id"].startswith(("cfr-1006", "ip-")) for h in out["results"])


async def test_recent_transactions(mcp_url, mode):
    s = scenario("failed_transfer_not_reversed")
    async with mcp_client(mcp_url, mode=mode) as client:
        out = await call_ok(
            client,
            "query_transactions",
            {"query_name": "recent_transactions", "customer_id": s["customer_id"], "days": 30},
        )
    assert out["row_count"] == len(out["rows"]) > 0
    assert all(r["customer_id"] == s["customer_id"] for r in out["rows"])
    failed = [r for r in out["rows"] if r["txn_id"] == s["txn_ids"][0]]
    assert failed and failed[0]["status"] == "failed" and failed[0]["amount_usd"] == s["amount_usd"]
    # Newest first, inside the window ending at DATA_AS_OF.
    times = [r["ts"] for r in out["rows"]]
    assert times == sorted(times, reverse=True)


async def test_limit_is_respected(mcp_url):
    s = scenario("failed_transfer_not_reversed")
    async with mcp_client(mcp_url) as client:
        out = await call_ok(
            client,
            "query_transactions",
            {
                "query_name": "recent_transactions",
                "customer_id": s["customer_id"],
                "days": 180,
                "limit": 2,
            },
        )
    assert out["row_count"] <= 2


async def test_transaction_by_id(mcp_url):
    s = scenario("failed_transfer_not_reversed")
    async with mcp_client(mcp_url) as client:
        out = await call_ok(
            client,
            "query_transactions",
            {"query_name": "transaction_by_id", "txn_id": s["txn_ids"][0]},
        )
    # The planted failed transfer was never reversed: no linked rows.
    assert [r["txn_id"] for r in out["rows"]] == s["txn_ids"]


async def test_transaction_by_id_shows_reversal_both_ways(mcp_url, owner):
    original, reversal = owner.execute(
        "SELECT related_txn_id, txn_id FROM transactions WHERE related_txn_id IS NOT NULL LIMIT 1"
    ).fetchone()
    async with mcp_client(mcp_url) as client:
        for txn_id in (original, reversal):
            out = await call_ok(
                client, "query_transactions", {"query_name": "transaction_by_id", "txn_id": txn_id}
            )
            assert {original, reversal} <= {r["txn_id"] for r in out["rows"]}


async def test_disputes_for_customer(mcp_url):
    s = scenario("duplicate_card_charge")
    async with mcp_client(mcp_url) as client:
        out = await call_ok(
            client,
            "query_transactions",
            {"query_name": "disputes_for_customer", "customer_id": s["customer_id"]},
        )
    assert s["dispute_id"] in {r["dispute_id"] for r in out["rows"]}


async def test_customer_profile_is_masked(mcp_url):
    s = scenario("loan_autopay_returned")
    async with mcp_client(mcp_url) as client:
        out = await call_ok(
            client,
            "query_transactions",
            {"query_name": "customer_profile", "customer_id": s["customer_id"]},
        )
    profile, *accounts = out["rows"]
    assert profile["record"] == "profile" and profile["customer_id"] == s["customer_id"]
    assert "full_name" not in profile
    assert accounts and all(a["record"] == "account" for a in accounts)
    assert all(len(a["account_last4"]) == 4 and "account_id" not in a for a in accounts)


async def test_health(mcp_url):
    import httpx

    body = httpx.get(mcp_url.removesuffix("/mcp") + "/health").json()
    assert body == {"status": "ok", "models": True, "postgres": True, "qdrant": True}
