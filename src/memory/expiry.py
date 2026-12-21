"""Memory retention: `expire()` deletes rows past `expires_at`; `erase_customer()` deletes a
customer's episodic memory on request. Both write an audit row (fail closed: an erasure that
cannot be audited is rolled back).
"""

from __future__ import annotations

from typing import Any

from psycopg import AsyncConnection

from copilot.audit import get_audit_sink

_EXPIRE_EPISODIC = "DELETE FROM memory_episodic WHERE expires_at <= now()"
_EXPIRE_SEMANTIC = "DELETE FROM memory_semantic WHERE expires_at <= now()"
_ERASE_CUSTOMER = "DELETE FROM memory_episodic WHERE customer_id = %(customer_id)s"


async def expire(conn: AsyncConnection[Any], *, actor: str = "memory:expiry") -> dict[str, int]:
    async with conn.transaction():
        episodic = (await conn.execute(_EXPIRE_EPISODIC)).rowcount
        semantic = (await conn.execute(_EXPIRE_SEMANTIC)).rowcount
        counts = {"episodic": episodic, "semantic": semantic}
        await get_audit_sink().record(None, actor, "memory_expire", counts)
    return counts


async def erase_customer(conn: AsyncConnection[Any], customer_id: str, *, actor: str) -> int:
    """Delete every episodic row for the customer. Semantic facts hold no customer data."""
    async with conn.transaction():
        deleted = (await conn.execute(_ERASE_CUSTOMER, {"customer_id": customer_id})).rowcount
        await get_audit_sink().record(
            None, actor, "erasure", {"customer_id": customer_id, "episodic_deleted": deleted}
        )
    return deleted
