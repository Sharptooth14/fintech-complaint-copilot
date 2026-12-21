"""Delete expired memory rows, or erase one customer's episodic memory.

uv run python scripts/expire_memory.py
uv run python scripts/expire_memory.py --erase-customer CUST-901001
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re

import psycopg

from common.config import get_settings
from common.db import psycopg_dsn
from copilot.audit import PgAuditSink, set_audit_sink
from memory.expiry import erase_customer, expire


async def main(customer_id: str | None) -> dict[str, int]:
    sink = PgAuditSink.from_settings()
    set_audit_sink(sink)
    try:
        async with await psycopg.AsyncConnection.connect(
            psycopg_dsn(get_settings().database_url)
        ) as conn:
            if customer_id:
                n = await erase_customer(conn, customer_id, actor="cli:expire_memory")
                return {"episodic_deleted": n}
            return await expire(conn, actor="cli:expire_memory")
    finally:
        await sink.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--erase-customer", metavar="CUST-######")
    args = parser.parse_args()
    if args.erase_customer and not re.fullmatch(r"CUST-\d{6}", args.erase_customer):
        parser.error("customer id must look like CUST-123456")
    print(json.dumps(asyncio.run(main(args.erase_customer))))
