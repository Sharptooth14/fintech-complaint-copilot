import json

import pytest

from common.config import Settings
from mcp_server.errors import ErrorCode, ToolError
from mcp_server.schemas import PolicyHit, QueryTransactionsOutput
from mcp_server.server import Backends, create_server, resolve_case_id, row_count


class FakeAudit:
    def __init__(self, fail=False):
        self.fail = fail
        self.rows = []

    async def record(self, case_id, detail):
        if self.fail:
            raise ToolError(ErrorCode.AUDIT_UNAVAILABLE, "audit log unavailable")
        self.rows.append((case_id, detail))


class FakeRetriever:
    async def search(self, query, *, top_k, product, source):
        self.last = (query, top_k, product, source)
        hit = PolicyHit(
            chunk_id="ip-03:x", doc_title="T", section="S", text="t", score=1.0, source_url="u"
        )
        return [hit]


class FakeQueries:
    def __init__(self, error=None):
        self.error = error

    async def run(self, args):
        if self.error:
            raise self.error
        return QueryTransactionsOutput(query_name=args.query_name, row_count=1, rows=[{"a": "1"}])


def make_server(audit=None, queries=None, ready=True):
    server = create_server(Settings())
    server.backends = Backends(
        retriever=FakeRetriever(),
        queries=queries or FakeQueries(),
        audit=audit or FakeAudit(),
        ro_pool=None,
        audit_pool=None,
        qdrant=None,
        ready=ready,
    )
    return server


@pytest.mark.anyio
async def test_lists_exactly_two_read_only_tools():
    tools = await make_server().list_tools()
    assert [t.name for t in tools] == ["search_policies", "query_transactions"]
    for t in tools:
        assert t.annotations.read_only_hint is True
        assert t.output_schema["type"] == "object"
        assert t.input_schema["type"] == "object"


@pytest.mark.anyio
async def test_success_is_structured_and_audited():
    audit = FakeAudit()
    server = make_server(audit)
    result = await server.call_tool("search_policies", {"query": "late fee", "case_id": "CASE-7"})
    assert not result.is_error
    assert result.structured_content["results"][0]["chunk_id"] == "ip-03:x"
    assert json.loads(result.content[0].text) == result.structured_content
    [(case_id, detail)] = audit.rows
    assert case_id == "CASE-7"
    assert detail["row_count"] == 1 and detail["error_code"] is None
    assert "case_id" not in detail["args"]


@pytest.mark.anyio
async def test_validation_error_is_audited():
    audit = FakeAudit()
    result = await make_server(audit).call_tool("search_policies", {"query": "x", "top_k": 50})
    assert result.is_error and result.structured_content["error_code"] == "INVALID_ARGUMENT"
    [(_, detail)] = audit.rows
    assert detail["error_code"] == "INVALID_ARGUMENT" and detail["row_count"] is None


@pytest.mark.anyio
async def test_handler_tool_error_is_returned_and_audited():
    audit = FakeAudit()
    server = make_server(audit, FakeQueries(ToolError(ErrorCode.NOT_FOUND, "nope")))
    result = await server.call_tool(
        "query_transactions", {"query_name": "transaction_by_id", "txn_id": "TXN-0000000001"}
    )
    assert result.structured_content["error_code"] == "NOT_FOUND"
    assert audit.rows[0][1]["error_code"] == "NOT_FOUND"


@pytest.mark.anyio
async def test_unexpected_exception_is_generic_and_audited():
    audit = FakeAudit()
    server = make_server(audit, FakeQueries(RuntimeError("secret detail")))
    result = await server.call_tool(
        "query_transactions", {"query_name": "customer_profile", "customer_id": "CUST-000001"}
    )
    assert result.structured_content == {
        "error_code": "BACKEND_UNAVAILABLE",
        "message": "internal error",
    }
    assert len(audit.rows) == 1


@pytest.mark.anyio
async def test_fail_closed_when_audit_unavailable():
    server = make_server(FakeAudit(fail=True))
    result = await server.call_tool(
        "query_transactions", {"query_name": "customer_profile", "customer_id": "CUST-000001"}
    )
    assert result.is_error
    assert result.structured_content["error_code"] == "AUDIT_UNAVAILABLE"
    assert "rows" not in json.dumps(result.structured_content)


@pytest.mark.anyio
async def test_not_ready_returns_backend_unavailable():
    audit = FakeAudit()
    result = await make_server(audit, ready=False).call_tool("search_policies", {"query": "abc"})
    assert result.structured_content["error_code"] == "BACKEND_UNAVAILABLE"
    assert len(audit.rows) == 1


@pytest.mark.anyio
async def test_no_backends_fails_closed():
    server = create_server(Settings())
    result = await server.call_tool("search_policies", {"query": "abc"})
    assert result.structured_content["error_code"] == "AUDIT_UNAVAILABLE"


@pytest.mark.anyio
async def test_unknown_tool():
    result = await make_server().call_tool("drop_tables", {})
    assert result.is_error and result.structured_content["error_code"] == "INVALID_ARGUMENT"


def test_case_id_header_wins_over_argument():
    assert resolve_case_id({"x-case-id": "CASE-H"}, {"case_id": "CASE-A"}) == "CASE-H"
    assert resolve_case_id({}, {"case_id": "CASE-A"}) == "CASE-A"
    assert resolve_case_id(None, {}) is None


@pytest.mark.parametrize("bad", ["has space", "x" * 65, 123, "a;b"])
def test_malformed_case_id(bad):
    with pytest.raises(ToolError) as info:
        resolve_case_id(None, {"case_id": bad})
    assert info.value.code is ErrorCode.INVALID_ARGUMENT


@pytest.mark.anyio
async def test_malformed_case_id_is_audited_without_case():
    audit = FakeAudit()
    result = await make_server(audit).call_tool(
        "search_policies", {"query": "abc", "case_id": "bad id"}
    )
    assert result.structured_content["error_code"] == "INVALID_ARGUMENT"
    assert audit.rows[0][0] is None


def test_row_count_other_models():
    from pydantic import BaseModel

    class Other(BaseModel):
        pass

    assert row_count(Other()) == 0


@pytest.mark.anyio
async def test_health_reports_unavailable_before_startup():
    server = create_server(Settings())
    response = await server._health(None)
    assert response.status_code == 503
    assert json.loads(response.body) == {
        "status": "unavailable",
        "models": False,
        "postgres": False,
        "qdrant": False,
    }
