"""Seed Postgres with the deterministic synthetic bank.

    uv run python scripts/seed.py              # full: 2,000 customers, ~210k transactions
    uv run python scripts/seed.py --fixtures   # CI: 60 customers + all planted scenarios

Existing customer, account, transaction and dispute rows are replaced. Planted scenario
ground truth is written to eval/scenarios.json (identical in both modes).
"""

import argparse
import json
import time
from dataclasses import astuple
from pathlib import Path

from common.config import get_settings
from common.db import connect
from datagen.synthetic import generate

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "customers": "customer_id, full_name, city, state, kyc_tier, created_at",
    "accounts": "account_id, customer_id, product, account_last4, status, opened_at",
    "transactions": (
        "txn_id, account_id, ts, amount_usd, direction, merchant, channel, status, "
        "description, related_txn_id"
    ),
    "disputes": "dispute_id, txn_id, opened_at, reason, state, resolved_at",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", action="store_true", help="small dataset for CI")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    settings = get_settings()
    data = generate(
        n_customers=60 if args.fixtures else 2000, seed=args.seed, as_of=settings.data_as_of
    )
    rows = {
        "customers": data.customers,
        "accounts": data.accounts,
        "transactions": data.transactions,
        "disputes": data.disputes,
    }
    with connect(settings.database_url) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE disputes, transactions, accounts, customers")
        for table, cols in TABLES.items():
            with cur.copy(f"COPY {table} ({cols}) FROM STDIN") as copy:
                for obj in rows[table]:
                    copy.write_row(astuple(obj))
        cur.execute("ANALYZE customers, accounts, transactions, disputes")

    out = ROOT / "eval" / "scenarios.json"
    out.write_text(json.dumps(data.scenarios, indent=2) + "\n")
    counts = ", ".join(f"{t}={len(r)}" for t, r in rows.items())
    print(
        f"seeded {counts} in {time.perf_counter() - t0:.1f}s; scenarios -> {out.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
