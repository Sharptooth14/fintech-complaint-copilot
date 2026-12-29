"""TF-IDF + logistic regression baseline for product and issue (P6.9).

    uv run python scripts/baseline_tfidf.py [--mlflow]

Trains on the 6,000 train examples of `data/interim/selected.parquet`, picks C on val, reports
on the 600 test examples with `evals.triage_metrics` (product and issue only), and writes
`eval/reports/finetune/tfidf.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from common.config import get_settings
from evals.triage_metrics import score

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "data" / "interim" / "selected.parquet"
OUT = ROOT / "eval" / "reports" / "finetune" / "tfidf.json"
EXPERIMENT = "triage-finetune"
C_GRID = (0.3, 1.0, 3.0, 10.0)
FIELDS = ("product", "issue")


def pipeline(c: float) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000),
        LogisticRegression(C=c, max_iter=2000, class_weight="balanced"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--mlflow", action="store_true", help="log a run to MLflow")
    args = parser.parse_args()

    df = pd.read_parquet(SELECTED)
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    t0 = time.monotonic()
    best: dict[str, float] = {}
    preds: dict[str, list[str]] = {}
    for field in FIELDS:
        val_f1 = {}
        for c in C_GRID:
            m = pipeline(c).fit(parts["train"]["complaint"], parts["train"][field])
            p = m.predict(parts["val"]["complaint"])
            golds = [{field: g} for g in parts["val"][field]]
            val_f1[c] = score(golds, [{field: x} for x in p], raw=False)[f"{field}_macro_f1"]
        best[field] = max(val_f1, key=lambda c: val_f1[c])
        model = pipeline(best[field]).fit(
            pd.concat([parts["train"]["complaint"], parts["val"]["complaint"]]),
            pd.concat([parts["train"][field], parts["val"][field]]),
        )
        preds[field] = list(model.predict(parts["test"]["complaint"]))
        print(f"  {field}: C={best[field]} (val macro-F1 {val_f1[best[field]]:.3f})")
    test = parts["test"]
    golds = test[list(FIELDS)].to_dict("records")
    rows = [dict(zip(FIELDS, vals, strict=True)) for vals in zip(*preds.values(), strict=True)]
    metrics = score(golds, rows, raw=False)
    report: dict[str, Any] = {
        "system": "tfidf_logreg",
        "params": {"C_product": best["product"], "C_issue": best["issue"], "ngrams": "1-2"},
        "metrics": metrics,
        "seconds": round(time.monotonic() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name="tfidf-baseline"):
            mlflow.set_tags({"system": "tfidf_logreg", "split": "test", "source": "local"})
            mlflow.log_params(report["params"])
            mlflow.log_metrics({k: v for k, v in metrics.items() if k != "n"})
            mlflow.log_artifact(str(OUT))


if __name__ == "__main__":
    main()
