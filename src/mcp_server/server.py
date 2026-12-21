"""copilot-tools: the MCP server with exactly two tools, over streamable HTTP.

    uv run python -m mcp_server.server          # 0.0.0.0:8765, endpoint /mcp, GET /health

Every safety rule lives here, not in the agent: arguments are validated by this server (so a
violation is a structured error with an audit row, never a raw SDK message), queries are named
and run as a read-only role, and no data leaves without an audit row (fail closed).
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from mcp_types import Tool as MCPTool
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ValidationError
from qdrant_client import AsyncQdrantClient
from starlette.requests import Request
from starlette.responses import JSONResponse

from common.config import Settings, get_settings
from common.db import psycopg_dsn
from mcp_server.audit import AuditLogger, build_detail
from mcp_server.errors import ErrorCode, ToolError, from_validation_error
from mcp_server.queries import TransactionQueries
from mcp_server.retrieval import HybridRetriever, RetrieverConfig
from mcp_server.schemas import (
    CASE_ID_PATTERN,
    QueryTransactionsInput,
    QueryTransactionsOutput,
    SearchPoliciesInput,
    SearchPoliciesOutput,
    tool_input_schema,
)

SERVER_NAME = "copilot-tools"
CASE_ID_HEADER = "x-case-id"

log = logging.getLogger(__name__)

SEARCH_POLICIES_DESCRIPTION = """\
Search US consumer-finance regulations (Reg E, Reg Z, FCRA, FDCPA) and the company's internal \
complaint-handling policies. Returns the most relevant passages with their title, section and \
source URL. Filter by product and/or source when you know them. Cite chunk_id for every claim \
you base on a passage."""

QUERY_TRANSACTIONS_DESCRIPTION = """\
Run one named, read-only query over the customer's masked banking records (no names; account \
numbers show the last 4 digits only). query_name is one of:
- recent_transactions: the customer's transactions in the last `days` days (needs customer_id)
- transaction_by_id: one transaction plus any linked reversal or refund (needs txn_id; \
customer_id is optional and must own the transaction)
- disputes_for_customer: the customer's disputes, newest first (needs customer_id)
- customer_profile: city, state, KYC tier and the customer's accounts (needs customer_id)
Amounts are USD strings; times are ISO 8601 UTC."""

READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


@dataclass
class Backends:
    retriever: HybridRetriever
    queries: TransactionQueries
    audit: AuditLogger
    ro_pool: AsyncConnectionPool[Any]
    audit_pool: AsyncConnectionPool[Any]
    qdrant: AsyncQdrantClient
    ready: bool = False


Handler = Callable[[Any], Awaitable[BaseModel]]


@dataclass
class ToolSpec:
    name: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    description: str
    handler: Handler = field(repr=False)

    def to_mcp(self) -> MCPTool:
        return MCPTool(
            name=self.name,
            description=self.description,
            input_schema=tool_input_schema(self.input_model),
            output_schema=self.output_model.model_json_schema(),
            annotations=READ_ONLY,
        )


def row_count(output: BaseModel) -> int:
    if isinstance(output, QueryTransactionsOutput):
        return output.row_count
    if isinstance(output, SearchPoliciesOutput):
        return len(output.results)
    return 0


def resolve_case_id(headers: Mapping[str, str] | None, args: Mapping[str, Any]) -> str | None:
    """Prefer the header (set by the application); fall back to the ``case_id`` argument."""
    raw = (headers or {}).get(CASE_ID_HEADER) or args.get("case_id")
    if raw is None:
        return None
    if not isinstance(raw, str) or not re.fullmatch(CASE_ID_PATTERN, raw):
        raise ToolError(ErrorCode.INVALID_ARGUMENT, "case_id: malformed")
    return raw


def success_result(output: BaseModel) -> CallToolResult:
    data = output.model_dump(mode="json")
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(data, ensure_ascii=False))],
        structured_content=data,
    )


class CopilotToolsServer(MCPServer[Any]):
    """MCPServer with the two tools defined here rather than through the SDK's decorators.

    ``list_tools`` and ``call_tool`` are overridden so the advertised schemas are exactly the
    ones in ``schemas.py`` and the raw arguments reach our own validation and audit path.
    """

    def __init__(self, settings: Settings) -> None:
        self.app_settings = settings
        self.backends: Backends | None = None
        super().__init__(
            name=SERVER_NAME,
            instructions="Read-only tools for complaint investigation. Errors carry error_code.",
            lifespan=self._lifespan,
        )
        self.specs = {
            spec.name: spec
            for spec in (
                ToolSpec(
                    "search_policies",
                    SearchPoliciesInput,
                    SearchPoliciesOutput,
                    SEARCH_POLICIES_DESCRIPTION,
                    self._search_policies,
                ),
                ToolSpec(
                    "query_transactions",
                    QueryTransactionsInput,
                    QueryTransactionsOutput,
                    QUERY_TRANSACTIONS_DESCRIPTION,
                    self._query_transactions,
                ),
            )
        }
        self.custom_route("/health", methods=["GET"])(self._health)

    # --- lifecycle -------------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def _lifespan(self, _: MCPServer[Any]) -> AsyncIterator[None]:
        s = self.app_settings
        ro_pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            psycopg_dsn(s.mcp_database_url),
            min_size=1,
            max_size=4,
            open=False,
            kwargs={"autocommit": True, "connect_timeout": 5},
        )
        audit_pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            psycopg_dsn(s.audit_database_url),
            min_size=1,
            max_size=2,
            open=False,
            kwargs={"autocommit": True, "connect_timeout": 5},
        )
        # Opening does not wait for connections, so the server starts even if Postgres is late;
        # /health reports it and tool calls return BACKEND_UNAVAILABLE / AUDIT_UNAVAILABLE.
        await ro_pool.open(wait=False)
        await audit_pool.open(wait=False)
        qdrant = AsyncQdrantClient(url=s.qdrant_url, timeout=5)
        config = RetrieverConfig(
            mode=s.retrieval_mode,
            prefetch_limit=s.retrieval_prefetch_limit,
            rrf_k=s.retrieval_rrf_k,
        )
        self.backends = Backends(
            retriever=HybridRetriever(qdrant, config),
            queries=TransactionQueries(ro_pool, s.data_as_of),
            audit=AuditLogger(audit_pool),
            ro_pool=ro_pool,
            audit_pool=audit_pool,
            qdrant=qdrant,
        )
        t0 = time.perf_counter()
        await anyio.to_thread.run_sync(HybridRetriever.load_models)
        self.backends.ready = True
        log.info("embedding models warm in %.1fs", time.perf_counter() - t0)
        try:
            yield None
        finally:
            self.backends.ready = False
            await qdrant.close()
            await ro_pool.close()
            await audit_pool.close()

    async def _health(self, _: Request) -> JSONResponse:
        b = self.backends
        checks = {"models": bool(b and b.ready), "postgres": False, "qdrant": False}
        if b is not None:
            with contextlib.suppress(Exception):
                async with b.ro_pool.connection(timeout=2) as conn:
                    await conn.execute("SELECT 1")
                checks["postgres"] = True
            with contextlib.suppress(Exception):
                checks["qdrant"] = await b.qdrant.collection_exists(b.retriever.config.collection)
        ok = all(checks.values())
        return JSONResponse({"status": "ok" if ok else "unavailable", **checks}, 200 if ok else 503)

    # --- MCP surface -----------------------------------------------------------------------

    async def list_tools(self) -> list[MCPTool]:
        return [spec.to_mcp() for spec in self.specs.values()]

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[Any, Any] | None = None
    ) -> CallToolResult:
        spec = self.specs.get(name)
        if spec is None:
            return ToolError(ErrorCode.INVALID_ARGUMENT, f"unknown tool {name!r}").to_result()
        return await self.dispatch(spec, arguments, _headers(context))

    async def dispatch(
        self, spec: ToolSpec, arguments: dict[str, Any], headers: Mapping[str, str] | None
    ) -> CallToolResult:
        """Validate, run, audit. The audit row is written for every outcome, including errors."""
        t0 = time.perf_counter()
        case_id: str | None = None
        output: BaseModel | None = None
        error: ToolError | None = None
        try:
            case_id = resolve_case_id(headers, arguments)
            if self.backends is None or not self.backends.ready:
                raise ToolError(ErrorCode.BACKEND_UNAVAILABLE, "server is starting")
            try:
                args = spec.input_model.model_validate(arguments)
            except ValidationError as exc:
                raise from_validation_error(exc) from exc
            output = await spec.handler(args)
        except ToolError as exc:
            error = exc
        except Exception:
            log.exception("tool %s failed unexpectedly", spec.name)
            error = ToolError(ErrorCode.BACKEND_UNAVAILABLE, "internal error")

        detail = build_detail(
            spec.name,
            arguments,
            row_count=None if output is None else row_count(output),
            latency_ms=round((time.perf_counter() - t0) * 1000),
            error_code=None if error is None else error.code.value,
        )
        if self.backends is None:
            return ToolError(ErrorCode.AUDIT_UNAVAILABLE, "audit log unavailable").to_result()
        try:
            await self.backends.audit.record(case_id, detail)
        except ToolError as audit_error:
            return audit_error.to_result()  # fail closed: no data without an audit row

        if error is not None:
            return error.to_result()
        assert output is not None
        return success_result(output)

    # --- tools -----------------------------------------------------------------------------

    async def _search_policies(self, args: SearchPoliciesInput) -> SearchPoliciesOutput:
        assert self.backends is not None
        hits = await self.backends.retriever.search(
            args.query, top_k=args.top_k, product=args.product, source=args.source
        )
        return SearchPoliciesOutput(results=hits)

    async def _query_transactions(self, args: QueryTransactionsInput) -> QueryTransactionsOutput:
        assert self.backends is not None
        return await self.backends.queries.run(args)


def _headers(context: Context[Any, Any] | None) -> Mapping[str, str] | None:
    if context is None:
        return None
    try:
        return context.headers
    except ValueError:  # no request (in-process call)
        return None


def create_server(settings: Settings | None = None) -> CopilotToolsServer:
    return CopilotToolsServer(settings or get_settings())


def main() -> None:
    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    server = create_server(settings)
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=settings.mcp_allowed_hosts,
        allowed_origins=[f"http://{h}" for h in settings.mcp_allowed_hosts],
    )
    server.run(
        "streamable-http",
        host=settings.mcp_host,
        port=settings.mcp_port,
        streamable_http_path="/mcp",
        transport_security=security,
    )


if __name__ == "__main__":
    main()
