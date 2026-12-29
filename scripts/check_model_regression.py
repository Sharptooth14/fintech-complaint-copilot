"""CI regression gate for the champion triage GGUF (P6.19).

    uv run python scripts/check_model_regression.py eval/reports/finetune/gguf_champion-ci_n20.json
    uv run python scripts/check_model_regression.py REPORT --write-reference   # after promotion

REPORT is `scripts/eval_gguf.py --prompt ft --limit 20` run against the champion. The gate
(`evals.promotion.regression_check`) needs 100% valid JSON and product accuracy no more than
5 points below `eval/model_regression/reference.json`, the same slice measured when the champion
was promoted. The reference names the champion it belongs to; the gate fails if
`models/champion.txt` has moved on, so a new champion also needs a new reference
(`--write-reference` from its own slice run, served CPU-only with `TRIAGE_GPU_LAYERS=0` as in
CI). Latency is recorded but not gated: CI runners differ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals.promotion import regression_check

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "eval" / "model_regression" / "reference.json"
CHAMPION_TXT = ROOT / "models" / "champion.txt"
KEYS = ("n", "json_valid", "product_accuracy", "issue_accuracy", "latency_median_s")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("--write-reference", action="store_true")
    args = parser.parse_args()

    report = json.loads(args.report.read_text())
    metrics = {k: report["metrics"][k] for k in KEYS}
    champion = CHAMPION_TXT.read_text().strip()

    if args.write_reference:
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        ref = {"champion": champion, "prompt": "triage_ft", "metrics": metrics}
        ref["hardware"] = f"CPU only: {report.get('tags', {}).get('cpu')}"
        REFERENCE.write_text(json.dumps(ref, indent=2) + "\n")
        print(f"wrote {REFERENCE.relative_to(ROOT)} for {champion}")
        return 0

    ref = json.loads(REFERENCE.read_text())
    if ref["champion"] != champion:
        print(f"FAIL: reference is for {ref['champion']}, champion is {champion}")
        return 1
    decision = regression_check(metrics, ref["metrics"])
    for k in KEYS:
        print(f"  {k:18} {metrics[k]:8.3f}  ref {ref['metrics'][k]:8.3f}")
    print("PASS" if decision.promote else "FAIL: " + "; ".join(decision.reasons))
    return 0 if decision.promote else 1


if __name__ == "__main__":
    sys.exit(main())
