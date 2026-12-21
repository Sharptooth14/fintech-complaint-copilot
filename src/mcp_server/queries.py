"""The four named, read-only queries behind ``query_transactions``.

Least privilege at the tool layer: the model picks a query by name and supplies typed,
pattern-checked parameters. SQL text is a fixed constant per query, every value is bound with
psycopg ``%(name)s`` placeholders, and the connection runs as ``copilot_ro``, which can SELECT
only the masked ``v_*`` views, read-only, with a 2 s statement timeout.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Final

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from mcp_server.errors import ErrorCode, ToolError
from mcp_server.schemas import MAX_TEXT_CHARS, Cell, QueryTransactionsInput, QueryTransactionsOutput

RECENT_TRANSACTIONS: Final = (
    "SELECT txn_id, customer_id, product, account_last4, ts, amount_usd, direction, merchant,"
    " channel, status, description, related_txn_id FROM v_transactions"
    " WHERE customer_id = %(customer_id)s"
    " AND ts > %(as_of)s - make_interval(days => %(days)s) AND ts <= %(as_of)s"
    " ORDER BY ts DESC LIMIT %(limit)s"
)

# The transaction, any row pointing at it (a reversal or refund), and the row it points at.
TRANSACTION_BY_ID: Final = (
    "SELECT txn_id, customer_id, product, account_last4, ts, amount_usd, direction, merchant,"
    " channel, status, description, related_txn_id FROM v_transactions"
    " WHERE txn_id = %(txn_id)s"
    " OR related_txn_id = %(txn_id)s"
    " OR txn_id = (SELECT related_txn_id FROM v_transactions WHERE txn_id = %(txn_id)s)"
    " ORDER BY ts LIMIT %(limit)s"
)

DISPUTES_FOR_CUSTOMER: Final = (
    "SELECT dispute_id, txn_id, product, account_last4, amount_usd, merchant, opened_at,"
    " reason, state, resolved_at FROM v_disputes"
    " WHERE customer_id = %(customer_id)s ORDER BY opened_at DESC LIMIT %(limit)s"
)

CUSTOMER_PROFILE: Final = (
    "SELECT customer_id, city, state, kyc_tier, created_at FROM v_customer_profile"
    " WHERE customer_id = %(customer_id)s"
)

CUSTOMER_ACCOUNTS: Final = (
    "SELECT product, account_last4, status, opened_at FROM v_accounts"
    " WHERE customer_id = %(customer_id)s ORDER BY opened_at LIMIT %(limit)s"
)


@dataclass(frozen=True)
class NamedQuery:
    name: str
    statements: tuple[str, ...]
    needs_customer: bool
    needs_txn: bool


NAMED_QUERIES: Final[Mapping[str, NamedQuery]] = {
    q.name: q
    for q in (
        NamedQuery("recent_transactions", (RECENT_TRANSACTIONS,), True, False),
        NamedQuery("transaction_by_id", (TRANSACTION_BY_ID,), False, True),
        NamedQuery("disputes_for_customer", (DISPUTES_FOR_CUSTOMER,), True, False),
        NamedQuery("customer_profile", (CUSTOMER_PROFILE, CUSTOMER_ACCOUNTS), True, False),
    )
}


def resolve(args: QueryTransactionsInput) -> NamedQuery:
    """Cross-field checks the schema cannot express."""
    query = NAMED_QUERIES.get(args.query_name)
    if query is None:  # unreachable while the schema enum matches the registry
        raise ToolError(ErrorCode.UNKNOWN_QUERY, f"query_name: unknown query {args.query_name!r}")
    if query.needs_customer and args.customer_id is None:
        raise ToolError(ErrorCode.MISSING_PARAMETER, f"customer_id: required for {args.query_name}")
    if query.needs_txn and args.txn_id is None:
        raise ToolError(ErrorCode.MISSING_PARAMETER, f"txn_id: required for {args.query_name}")
    return query


def bind_params(args: QueryTransactionsInput, as_of: datetime) -> dict[str, Any]:
    return {
        "customer_id": args.customer_id,
        "txn_id": args.txn_id,
        "days": args.days,
        "limit": args.limit,
        "as_of": as_of,
    }


def shape_value(value: Any) -> Cell:
    """Make a DB value JSON-safe: decimals as strings, times as ISO 8601, long text capped."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    text = str(value)
    return text if len(text) <= MAX_TEXT_CHARS else text[: MAX_TEXT_CHARS - 1] + "…"


def shape_rows(rows: Sequence[Mapping[str, Any]], **extra: Cell) -> list[dict[str, Cell]]:
    return [{**extra, **{k: shape_value(v) for k, v in row.items()}} for row in rows]


class TransactionQueries:
    def __init__(self, pool: AsyncConnectionPool[Any], as_of: datetime) -> None:
        self.pool = pool
        self.as_of = as_of

    async def run(self, args: QueryTransactionsInput) -> QueryTransactionsOutput:
        query = resolve(args)
        params = bind_params(args, self.as_of)
        try:
            async with self.pool.connection(timeout=5) as conn:
                results = []
                for statement in query.statements:
                    async with conn.cursor(row_factory=dict_row) as cur:
                        await cur.execute(statement, params)
                        results.append(await cur.fetchall())
        except psycopg.errors.QueryCanceled as exc:
            raise ToolError(ErrorCode.TIMEOUT, "query exceeded the 2 s statement timeout") from exc
        except (PoolTimeout, psycopg.Error) as exc:
            raise ToolError(ErrorCode.BACKEND_UNAVAILABLE, "transaction store unavailable") from exc

        rows = self._shape(args, results)
        return QueryTransactionsOutput(query_name=args.query_name, row_count=len(rows), rows=rows)

    @staticmethod
    def _shape(
        args: QueryTransactionsInput, results: list[list[dict[str, Any]]]
    ) -> list[dict[str, Cell]]:
        if args.query_name == "transaction_by_id":
            primary = next((r for r in results[0] if r["txn_id"] == args.txn_id), None)
            # A customer_id that does not own the transaction looks the same as a missing id,
            # so the tool cannot be used to probe other customers' transactions.
            if primary is None or args.customer_id not in (None, primary["customer_id"]):
                raise ToolError(ErrorCode.NOT_FOUND, "no transaction with that txn_id")
            owned = [r for r in results[0] if r["customer_id"] == primary["customer_id"]]
            return shape_rows(owned)
        if args.query_name == "customer_profile":
            profile, accounts = results
            if not profile:
                raise ToolError(ErrorCode.NOT_FOUND, "no customer with that customer_id")
            return shape_rows(profile, record="profile") + shape_rows(accounts, record="account")
        return shape_rows(results[0])
