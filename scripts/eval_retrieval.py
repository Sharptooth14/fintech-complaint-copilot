"""Retrieval eval: Recall@5 and MRR@10 of policy search over the hand-labelled query set.

    uv run python scripts/eval_retrieval.py                       # hybrid, prefetch 30
    uv run python scripts/eval_retrieval.py --mode dense --mlflow # log a retrieval-eval run
    uv run python scripts/eval_retrieval.py --min-recall 0.85 --min-mrr 0.70   # CI gate

Queries live in eval/retrieval/queries.jsonl and name relevant chunks by the ids pinned in
corpus/chunk_manifest.jsonl. The retriever is the one the MCP server uses (HybridRetriever),
called in-process, so the numbers measure retrieval and not transport.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient

from common.config import get_settings
from mcp_server.retrieval import HybridRetriever, RetrieverConfig

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "eval" / "retrieval" / "queries.jsonl"
MANIFEST = ROOT / "corpus" / "chunk_manifest.jsonl"
DEFAULT_OUT = ROOT / "eval" / "reports" / "retrieval.json"
EXPERIMENT = "retrieval-eval"
K_RECALL = 5
K_MRR = 10


@dataclass(frozen=True)
class Query:
    qid: str
    query: str
    relevant: tuple[str, ...]
    style: str
    product: str | None = None
    source: str | None = None


def load_queries(path: Path = QUERIES) -> list[Query]:
    queries = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            row["relevant"] = tuple(row["relevant"])
            queries.append(Query(**row))
    return queries


def check_labels(queries: list[Query], manifest: Path = MANIFEST) -> None:
    known = {json.loads(line)["chunk_id"] for line in manifest.read_text().splitlines() if line}
    unknown = sorted({c for q in queries for c in q.relevant} - known)
    if unknown:
        sys.exit(f"labels refer to chunk ids not in the manifest: {unknown[:10]}")
    qids = [q.qid for q in queries]
    if len(set(qids)) != len(qids):
        sys.exit("duplicate qids in the query set")


def recall_at(ranked: list[str], relevant: tuple[str, ...], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: tuple[str, ...], k: int) -> float:
    for rank, chunk_id in enumerate(ranked[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    return {
        "n": n,
        "recall_at_5": round(sum(r["recall_at_5"] for r in rows) / n, 4),
        "mrr_at_10": round(sum(r["rr_at_10"] for r in rows) / n, 4),
        "recall_at_10": round(sum(r["recall_at_10"] for r in rows) / n, 4),
    }


def score(queries: list[Query], ranked: dict[str, list[str]]) -> dict[str, Any]:
    rows = []
    for q in queries:
        r = ranked[q.qid]
        rows.append(
            {
                "qid": q.qid,
                "product": q.product or "cross_cutting",
                "style": q.style,
                "recall_at_5": recall_at(r, q.relevant, K_RECALL),
                "recall_at_10": recall_at(r, q.relevant, K_MRR),
                "rr_at_10": reciprocal_rank(r, q.relevant, K_MRR),
                "relevant": list(q.relevant),
                "top_5": r[:K_RECALL],
            }
        )
    by: dict[str, dict[str, list[dict[str, Any]]]] = {
        "product": defaultdict(list),
        "style": defaultdict(list),
    }
    for row in rows:
        by["product"][row["product"]].append(row)
        by["style"][row["style"]].append(row)
    return {
        "overall": summarize(rows),
        "by_product": {k: summarize(v) for k, v in sorted(by["product"].items())},
        "by_style": {k: summarize(v) for k, v in sorted(by["style"].items())},
        "misses": [r for r in rows if r["recall_at_5"] < 1.0],
    }


async def retrieve(
    queries: list[Query], config: RetrieverConfig, product_filter: bool
) -> dict[str, list[str]]:
    settings = get_settings()
    client = AsyncQdrantClient(url=settings.qdrant_url, timeout=30)
    retriever = HybridRetriever(client, config)
    try:
        await asyncio.to_thread(HybridRetriever.load_models)
        ranked = {}
        for q in queries:
            hits = await retriever.search(
                q.query,
                top_k=K_MRR,
                product=q.product if product_filter else None,
                source=q.source,
            )
            ranked[q.qid] = [h.chunk_id for h in hits]
        return ranked
    finally:
        await client.close()


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],  # noqa: S607
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],  # noqa: S607
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def log_mlflow(report: dict[str, Any], out: Path, run_name: str | None) -> str:
    import mlflow

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(report["params"])
        mlflow.set_tags(report["tags"])
        metrics = {k: v for k, v in report["overall"].items() if k != "n"}
        for product, m in report["by_product"].items():
            metrics[f"recall_at_5.{product}"] = m["recall_at_5"]
            metrics[f"mrr_at_10.{product}"] = m["mrr_at_10"]
        for style, m in report["by_style"].items():
            metrics[f"recall_at_5.{style}"] = m["recall_at_5"]
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out))
        return str(run.info.run_id)


def print_report(report: dict[str, Any]) -> None:
    o = report["overall"]
    print(f"{report['params']}")
    print(f"overall  n={o['n']}  Recall@5={o['recall_at_5']:.3f}  MRR@10={o['mrr_at_10']:.3f}")
    for group in ("by_product", "by_style"):
        for name, m in report[group].items():
            print(
                f"  {name:<18} n={m['n']:<3} R@5={m['recall_at_5']:.3f}  MRR={m['mrr_at_10']:.3f}"
            )
    print(f"misses (Recall@5 < 1): {len(report['misses'])}")
    for miss in report["misses"]:
        print(f"  {miss['qid']}: want {miss['relevant']} got {miss['top_5']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--mode", choices=["hybrid", "dense", "sparse"], default="hybrid")
    parser.add_argument("--prefetch", type=int, default=30, help="prefetch limit per retriever")
    parser.add_argument("--rrf-k", type=int, default=2, help="RRF constant k (hybrid only)")
    parser.add_argument("--no-product-filter", action="store_true")
    parser.add_argument("--collection", default="policies")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mlflow", action="store_true", help="log a run to MLflow")
    parser.add_argument("--run-name")
    parser.add_argument("--min-recall", type=float, help="fail if Recall@5 is below this")
    parser.add_argument("--min-mrr", type=float, help="fail if MRR@10 is below this")
    args = parser.parse_args()

    queries = load_queries()
    check_labels(queries)
    config = RetrieverConfig(
        mode=args.mode, prefetch_limit=args.prefetch, collection=args.collection, rrf_k=args.rrf_k
    )
    ranked = asyncio.run(retrieve(queries, config, product_filter=not args.no_product_filter))

    report = {
        "params": {
            "mode": args.mode,
            "prefetch_limit": args.prefetch,
            "rrf_k": args.rrf_k,
            "product_filter": not args.no_product_filter,
            "collection": args.collection,
            "n_queries": len(queries),
        },
        "tags": {
            "git_sha": git_sha(),
            "manifest_hash": file_hash(MANIFEST),
            "queries_hash": file_hash(QUERIES),
        },
        **score(queries, ranked),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print_report(report)
    if args.mlflow:
        print(f"mlflow run {log_mlflow(report, args.out, args.run_name)}")

    o = report["overall"]
    failed = [
        f"{name} {value:.3f} < {floor}"
        for name, value, floor in (
            ("Recall@5", o["recall_at_5"], args.min_recall),
            ("MRR@10", o["mrr_at_10"], args.min_mrr),
        )
        if floor is not None and value < floor
    ]
    if failed:
        sys.exit("below threshold: " + "; ".join(failed))


if __name__ == "__main__":
    main()
