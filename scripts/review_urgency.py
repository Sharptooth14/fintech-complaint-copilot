"""Hand-check 100 urgency labels and report agreement (P6.5).

    uv run python scripts/review_urgency.py            # label (resumable; q to stop)
    uv run python scripts/review_urgency.py --report   # accuracy and Cohen's kappa

Draws 100 examples at random (seed 7) from `data/interim/selected.parquet`, mixing rule and
Gemini labels in their natural proportion. Shows each complaint WITHOUT its silver label, asks
for low / medium / high, and saves answers to `data/interim/urgency_review.jsonl`. The report
compares the hand labels with the silver labels (overall, rule vs Gemini) and writes
`eval/reports/finetune/urgency_agreement.json`.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "data" / "interim" / "selected.parquet"
CACHE = ROOT / "data" / "interim" / "urgency_cache.jsonl"
REVIEW = ROOT / "data" / "interim" / "urgency_review.jsonl"
REPORT = ROOT / "eval" / "reports" / "finetune" / "urgency_agreement.json"
N = 100
SEED = 7
KEYS = {"l": "low", "m": "medium", "h": "high"}
LEVELS = ["low", "medium", "high"]


def sample() -> pd.DataFrame:
    df = pd.read_parquet(SELECTED)
    silver = {}
    for line in CACHE.read_text().splitlines():
        rec = json.loads(line)
        silver[int(rec["complaint_id"])] = rec["urgency"]
    has_rule = df["rule_urgency"].notna()  # NaN, not None, where no rule fired
    df["silver"] = df["rule_urgency"].where(has_rule, df["complaint_id"].astype(int).map(silver))
    if df["silver"].isna().any():
        raise SystemExit("Some examples have no silver label yet: finish label_urgency.py first")
    df["source"] = has_rule.map({True: "rule", False: "gemini"})
    return df.sample(n=N, random_state=SEED)


def reviewed() -> dict[int, str]:
    if not REVIEW.exists():
        return {}
    return {
        int(r["complaint_id"]): r["urgency"]
        for r in map(json.loads, REVIEW.read_text().splitlines())
    }


def label() -> None:
    rows = sample()
    done = reviewed()
    print((__doc__ or "").split("\n\n")[2])
    print("Urgency: high = fraud, scams, identity theft, unauthorized charges, threats,")
    print("harassment, legal action, repossession, foreclosure, servicemembers or elderly")
    print("customers, money the customer cannot access; medium = open money dispute or a")
    print("repeated failure to fix a problem; low = otherwise.\n")
    with REVIEW.open("a", encoding="utf-8") as out:
        for i, r in enumerate(rows.itertuples(), 1):
            if int(r.complaint_id) in done:
                continue
            print(f"\n[{i}/{N}] {r.product} / {r.issue}  (CFPB issue: {r.cfpb_issue})")
            print(textwrap.fill(r.complaint, 100))
            while True:
                ans = input("urgency [l/m/h, q=quit]: ").strip().lower()
                if ans == "q":
                    return
                if ans in KEYS:
                    break
            rec = {"complaint_id": int(r.complaint_id), "urgency": KEYS[ans]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
    print(f"\nAll {N} reviewed. Run with --report.")


def report() -> None:
    rows = sample()
    hand = reviewed()
    rows = rows[rows["complaint_id"].astype(int).isin(hand)]
    rows["hand"] = [hand[int(c)] for c in rows["complaint_id"]]

    def agree(g: pd.DataFrame) -> dict[str, Any]:
        if g.empty:
            return {"n": 0}
        return {
            "n": len(g),
            "accuracy": round(float((g["hand"] == g["silver"]).mean()), 3),
            "kappa": round(float(cohen_kappa_score(g["hand"], g["silver"], labels=LEVELS)), 3),
        }

    out = {
        "reviewed": len(rows),
        "overall": agree(rows),
        "rule": agree(rows[rows["source"] == "rule"]),
        "gemini": agree(rows[rows["source"] == "gemini"]),
        "confusion_hand_rows_silver_cols": confusion_matrix(
            rows["hand"], rows["silver"], labels=LEVELS
        ).tolist(),
        "labels": LEVELS,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--report", action="store_true", help="print the agreement report")
    args = parser.parse_args()
    report() if args.report else label()


if __name__ == "__main__":
    main()
