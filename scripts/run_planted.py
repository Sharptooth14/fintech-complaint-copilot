"""Run one planted scenario of each kind through the API and report latency and outcomes (P4.18).

    uv run python scripts/run_planted.py                       # API on localhost:8000
    uv run python scripts/run_planted.py --api http://localhost:8000 --out /tmp/planted.json

Each complaint is written from the customer's side of a planted scenario (eval/scenarios.json);
the fifth case omits the customer id to exercise the no-transactions path. Cases are left in
`pending_review`. Uses Gemini quota: about 8-10 model calls per case.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from typing import Any

import httpx

CASES: list[dict[str, Any]] = [
    {
        "scenario": "failed_transfer_not_reversed",
        "customer_id": "CUST-901001",
        "expect": {"outcome": "refund_full", "refund": "423.02"},
        "complaint": "I sent $423.02 to my landlord through your app at the start of December. "
        "The app said the transfer failed, but the money was taken from my checking account and "
        "it still has not come back. Call me on 555-201-7788. I need this for rent.",
    },
    {
        "scenario": "duplicate_card_charge",
        "customer_id": "CUST-902001",
        "expect": {"outcome": "refund_full", "refund": "326.07"},
        "complaint": "My credit card was charged twice for the same purchase of $326.07 at the "
        "same store on the same day. I only bought one item. Please remove the duplicate charge.",
    },
    {
        "scenario": "late_fee_dispute",
        "customer_id": "CUST-903001",
        "expect": {"outcome": "refund_full", "refund": "40.07"},
        "complaint": "My card payment was due on December 1 and I paid $540.33 that same day, but "
        "you still charged me a $32 late fee and interest the next day. I paid on time. Please "
        "reverse the late fee and the interest.",
    },
    {
        "scenario": "loan_autopay_returned",
        "customer_id": "CUST-904001",
        "expect": {"outcome": None, "refund": None},
        "complaint": "My personal loan autopay of $164.40 was returned twice at the end of "
        "November and I was charged a $25 returned payment fee each time. I had money in my "
        "account. Now I am worried about my credit. Please refund the fees.",
    },
    {
        "scenario": "no_customer_id",
        "customer_id": None,
        "expect": {"outcome": None, "refund": None},
        "complaint": "A debt collector keeps calling me at work about a medical bill I already "
        "paid two years ago. They called five times last week even after I told them to stop. "
        "I want this to end.",
    },
]


def run(api: str, analyst: str, only: str | None = None) -> list[dict[str, Any]]:
    results = []
    with httpx.Client(base_url=api, timeout=120) as client:
        health = client.get("/health").json()
        print("health:", health, file=sys.stderr)
        for case in CASES:
            if only and case["scenario"] != only:
                continue
            body = {"complaint": case["complaint"], "customer_id": case["customer_id"]}
            t0 = time.perf_counter()
            r = client.post("/cases", json=body, headers={"X-Analyst-Id": analyst})
            wall = time.perf_counter() - t0
            r.raise_for_status()
            c = r.json()
            draft = c.get("draft") or {}
            metrics = c.get("metrics") or {}
            row = {
                "scenario": case["scenario"],
                "case_id": c["case_id"],
                "status": c["status"],
                "failure_reason": c.get("failure_reason"),
                "wall_s": round(wall, 1),
                "steps_ms": {k: v.get("latency_ms") for k, v in metrics.items()},
                "model_calls": sum(v.get("model_calls", 0) for v in metrics.values()),
                "tool_calls": sum(v.get("tool_calls", 0) for v in metrics.values()),
                "fallback": any(v.get("fallback") for v in metrics.values()),
                "triage": c.get("triage"),
                "outcome": draft.get("outcome"),
                "refund": draft.get("refund_amount_usd"),
                "citations": draft.get("citations"),
                "postchecks_passed": (c.get("postchecks") or {}).get("passed"),
                "postcheck_failures": (c.get("postchecks") or {}).get("failures"),
                "expected": case["expect"],
            }
            results.append(row)
            print(json.dumps(row), file=sys.stderr)
    return results


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    walls = [r["wall_s"] for r in results if r["status"] == "pending_review"]
    return {
        "cases": len(results),
        "pending_review": len(walls),
        "wall_s_median": statistics.median(walls) if walls else None,
        "wall_s_max": max(walls) if walls else None,
        "postchecks_passed": sum(1 for r in results if r["postchecks_passed"]),
        "fallback_cases": sum(1 for r in results if r["fallback"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--analyst", default="analyst-demo")
    parser.add_argument("--out")
    parser.add_argument("--only", choices=[c["scenario"] for c in CASES])
    args = parser.parse_args()
    res = run(args.api, args.analyst, args.only)
    report = {"summary": summary(res), "cases": res}
    print(json.dumps(report["summary"], indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
