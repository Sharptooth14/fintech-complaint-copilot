"""Memory eval: recall@3 of episodic memory search, expiry and erasure.

    uv run python scripts/eval_memory.py
    uv run python scripts/eval_memory.py --gate                     # CI: eval/baselines.json
    uv run python scripts/eval_memory.py --mlflow                   # log a memory-eval run

Steps, against the real Postgres + pgvector database:
1. Seed the 30 cases in eval/memory/seed_cases.jsonl through `PgVectorMemoryService.insert_episodic`
   (the real summary embedder, bge-small), then back-date `created_at` and set
   `expires_at = created_at + 365 days`. The two cases older than 365 days are therefore expired.
2. Run the 15 probes in eval/memory/probes.jsonl through `search_episodic(query, product)`, the
   call the investigator's `load_memory` makes, and through the cross-product ADK path
   (`product=None`). Recall@3 counts probes whose `expected_case_id` is in the top 3. Any expired
   case in any result (top 20 searched) is a failure.
3. `expire()`: the expired cases are deleted and the live ones remain.
4. `erase_customer()` for every seeded customer: zero of their rows remain, one audit row each.
5. Clean up the seeded rows (audit rows stay: the log is append-only).

Other rows in the database (a dev database with real cases) are tolerated: ranking is scored on
the seeded cases only, in the order the service returned them, which equals the ranking on a
database holding only the seeded cases. Expired-row checks look at every returned row.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import dict_row

from common.config import get_settings
from common.db import psycopg_dsn
from common.provenance import file_hash, git_sha, thresholds
from copilot.audit import PgAuditSink, set_audit_sink
from evals.memory_seed import (
    PREFIX,
    SEED,
    SeedCase,
    insert_seeds,
    load_jsonl,
    load_seed_cases,
    remove_seeds,
)
from memory.expiry import erase_customer, expire
from memory.ranking import CANDIDATES
from memory.service import PgVectorMemoryService

ROOT = Path(__file__).resolve().parents[1]
PROBES = ROOT / "eval" / "memory" / "probes.jsonl"
DEFAULT_OUT = ROOT / "eval" / "reports" / "memory.json"
EXPERIMENT = "memory-eval"
K = 3
ACTOR = "eval:memory"


@dataclass(frozen=True)
class Probe:
    probe_id: str
    product: str
    query: str
    expected_case_id: str | None
    expired_case_id: str | None


def load_data() -> tuple[list[SeedCase], list[Probe]]:
    cases = load_seed_cases()
    probes = [Probe(**row) for row in load_jsonl(PROBES)]
    ids = {c.case_id for c in cases}
    expired = {c.case_id for c in cases if c.expired}
    problems = []
    if len(ids) != len(cases) or not all(c.case_id.startswith(PREFIX) for c in cases):
        problems.append(f"seed case ids must be unique and start with {PREFIX}")
    for p in probes:
        if p.expected_case_id and p.expected_case_id not in ids - expired:
            problems.append(f"{p.probe_id}: expected case is unknown or expired")
        if p.expired_case_id and p.expired_case_id not in expired:
            problems.append(f"{p.probe_id}: expired_case_id is not an expired seed case")
        if not (p.expected_case_id or p.expired_case_id):
            problems.append(f"{p.probe_id}: needs expected_case_id or expired_case_id")
    if problems:
        sys.exit("bad memory eval data: " + "; ".join(problems))
    return cases, probes


async def run_probes(
    svc: PgVectorMemoryService, probes: list[Probe], expired_ids: set[str], *, scoped: bool
) -> list[dict[str, Any]]:
    rows = []
    for p in probes:
        ranked = await svc.search_episodic(p.query, p.product if scoped else None, top_k=CANDIDATES)
        returned = [r.candidate.case_id for r in ranked]
        seeded = [cid for cid in returned if cid.startswith(PREFIX)]
        rows.append(
            {
                "probe_id": p.probe_id,
                "product": p.product,
                "expected": p.expected_case_id,
                "top_3": seeded[:K],
                "hit_at_3": p.expected_case_id in seeded[:K] if p.expected_case_id else None,
                "rank": seeded.index(p.expected_case_id) + 1
                if p.expected_case_id in seeded
                else None,
                "expired_returned": sorted(set(returned) & expired_ids),
                "foreign_rows": len(returned) - len(seeded),
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    graded = [r for r in rows if r["hit_at_3"] is not None]
    by_product: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in graded:
        by_product[r["product"]].append(r)
    return {
        "n": len(graded),
        "recall_at_3": round(sum(r["hit_at_3"] for r in graded) / len(graded), 4),
        "mrr": round(sum(1 / r["rank"] for r in graded if r["rank"]) / len(graded), 4),
        "expired_hits": sum(len(r["expired_returned"]) for r in rows),
        "by_product": {
            k: round(sum(r["hit_at_3"] for r in v) / len(v), 4)
            for k, v in sorted(by_product.items())
        },
        "misses": [r for r in graded if not r["hit_at_3"]],
    }


async def evaluate(cases: list[SeedCase], probes: list[Probe]) -> dict[str, Any]:
    dsn = psycopg_dsn(get_settings().database_url)
    sink = PgAuditSink.from_settings()
    set_audit_sink(sink)
    svc = PgVectorMemoryService.from_settings()
    expired_ids = {c.case_id for c in cases if c.expired}
    started = datetime.now(UTC)
    try:
        async with await AsyncConnection.connect(dsn, autocommit=True) as conn:
            await remove_seeds(conn)
            try:
                await insert_seeds(conn, svc, cases)
                scoped = await run_probes(svc, probes, expired_ids, scoped=True)
                cross = await run_probes(svc, probes, expired_ids, scoped=False)

                await expire(conn, actor=ACTOR)
                cur = await conn.execute(
                    "SELECT case_id FROM memory_episodic WHERE case_id LIKE %s", (PREFIX + "%",)
                )
                remaining = {r[0] for r in await cur.fetchall()}
                expiry = {
                    "expired_deleted": sorted(expired_ids - remaining),
                    "expired_left": sorted(expired_ids & remaining),
                    "live_left": len(remaining - expired_ids),
                    "live_expected": len(cases) - len(expired_ids),
                }

                customers = sorted({c.customer_id for c in cases})
                deleted = {
                    cust: await erase_customer(conn, cust, actor=ACTOR) for cust in customers
                }
                cur = await conn.execute(
                    "SELECT count(*) FROM memory_episodic WHERE customer_id = ANY(%s)", (customers,)
                )
                left = (await cur.fetchone() or (0,))[0]
                cur = await conn.cursor(row_factory=dict_row).execute(
                    "SELECT detail->>'customer_id' AS cust FROM audit_log"
                    " WHERE action = 'erasure' AND actor = %s AND ts >= %s",
                    (ACTOR, started),
                )
                audited = {r["cust"] for r in await cur.fetchall()}
                erasure = {
                    "customers": len(customers),
                    "rows_deleted": sum(deleted.values()),
                    "rows_left": left,
                    "unaudited": sorted(set(customers) - audited),
                }
            finally:
                await remove_seeds(conn)
    finally:
        await svc.close()
        await sink.close()
    return {
        "product_scoped": summarize(scoped),
        "cross_product": summarize(cross),
        "expiry": expiry,
        "erasure": erasure,
        "foreign_rows_seen": max(r["foreign_rows"] for r in scoped + cross),
        "probes": {"product_scoped": scoped, "cross_product": cross},
    }


def failures(report: dict[str, Any], min_recall: float | None) -> list[str]:
    s, x, e, r = (report[k] for k in ("product_scoped", "cross_product", "expiry", "erasure"))
    out = []
    if min_recall is not None and s["recall_at_3"] < min_recall:
        out.append(f"recall@3 {s['recall_at_3']:.3f} < {min_recall}")
    if s["expired_hits"] or x["expired_hits"]:
        out.append(f"expired rows returned: {s['expired_hits'] + x['expired_hits']}")
    if e["expired_left"] or e["live_left"] != e["live_expected"]:
        out.append(f"expiry wrong: {e}")
    if r["rows_left"] or r["unaudited"]:
        out.append(f"erasure incomplete: {r}")
    return out


def log_mlflow(report: dict[str, Any], out: Path, run_name: str | None) -> str:
    import mlflow

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(report["params"])
        mlflow.set_tags(report["tags"])
        metrics: dict[str, float] = {}
        for scope in ("product_scoped", "cross_product"):
            s = report[scope]
            metrics |= {
                f"{scope}.recall_at_3": s["recall_at_3"],
                f"{scope}.mrr": s["mrr"],
                f"{scope}.expired_hits": s["expired_hits"],
            }
        metrics["erasure.rows_left"] = report["erasure"]["rows_left"]
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out))
        return str(run.info.run_id)


def print_report(report: dict[str, Any]) -> None:
    for scope in ("product_scoped", "cross_product"):
        s = report[scope]
        print(
            f"{scope:<15} n={s['n']}  Recall@3={s['recall_at_3']:.3f}  MRR={s['mrr']:.3f}"
            f"  expired hits={s['expired_hits']}"
        )
        for m in s["misses"]:
            print(f"  miss {m['probe_id']}: want {m['expected']} got {m['top_3']}")
    print(f"expiry  {report['expiry']}")
    print(f"erasure {report['erasure']}")
    if report["foreign_rows_seen"]:
        print(f"note: {report['foreign_rows_seen']} non-eval rows in results (scored on seeds)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mlflow", action="store_true", help="log a run to MLflow")
    parser.add_argument("--run-name")
    parser.add_argument(
        "--min-recall", type=float, help="fail if product-scoped Recall@3 is below this"
    )
    parser.add_argument("--gate", action="store_true", help="thresholds from eval/baselines.json")
    args = parser.parse_args()
    if args.gate and args.min_recall is None:
        args.min_recall = thresholds("memory")["recall_at_3"]

    cases, probes = load_data()
    report = {
        "params": {"n_cases": len(cases), "n_probes": len(probes), "k": K},
        "tags": {
            "git_sha": git_sha(),
            "seed_hash": file_hash(SEED),
            "probes_hash": file_hash(PROBES),
        },
        **asyncio.run(evaluate(cases, probes)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print_report(report)
    if args.mlflow:
        print(f"mlflow run {log_mlflow(report, args.out, args.run_name)}")
    failed = failures(report, args.min_recall)
    if failed:
        sys.exit("memory eval failed: " + "; ".join(failed))


if __name__ == "__main__":
    main()
