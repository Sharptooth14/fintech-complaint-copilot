"""Register a triage GGUF in MLflow and promote it to `champion` if it passes the rule (P6.17).

    uv run python scripts/promote.py --report eval/reports/finetune/gguf_ft-q4km.json \
        --gguf-repo Sharptooth/complaint-triage-qwen3.5-4b-gguf --gguf-commit <sha> \
        --gguf-file <file>.gguf --adapter-commit <sha> --dataset-revision <sha> \
        [--reference-report <colab eval_qwen3.5-4b-base-5-shot.json>] [--dry-run]

`--report` is `eval_gguf.py` output on the full 600-example test split (a sliced run is
refused). The reference is the model version with alias `champion`; when there is none yet,
`--reference-report` (the Colab 5-shot base eval) is required. The rule is
`evals.promotion.decide`. Every candidate is registered as a version of `complaint-triage`
(tags: HF repo, commits, file, dataset revision, test metrics, decision); only a passing one
gets the `champion` alias and is written to `models/champion.txt`
(`<repo>@<commit>/<file>`), which `start_model_server.sh` downloads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common.config import get_settings
from evals.promotion import decide

ROOT = Path(__file__).resolve().parents[1]
CHAMPION_TXT = ROOT / "models" / "champion.txt"
MODEL_NAME = "complaint-triage"
ALIAS = "champion"
FULL_TEST = 600
METRIC_TAG = "metric."


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.4f}"


def champion_metrics(client: Any) -> dict[str, float] | None:
    from mlflow.exceptions import MlflowException

    try:
        version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except MlflowException:
        return None
    return {
        k.removeprefix(METRIC_TAG): float(v)
        for k, v in version.tags.items()
        if k.startswith(METRIC_TAG)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--gguf-repo", required=True)
    parser.add_argument("--gguf-commit", required=True)
    parser.add_argument("--gguf-file", required=True)
    parser.add_argument("--adapter-commit", default="")
    parser.add_argument("--dataset-revision", default="")
    parser.add_argument("--reference-report", type=Path, help="used when there is no champion")
    parser.add_argument("--dry-run", action="store_true", help="decide only; change nothing")
    args = parser.parse_args()

    report = json.loads(args.report.read_text())
    candidate: dict[str, float] = report["metrics"]
    if candidate.get("n") != FULL_TEST:
        raise SystemExit(f"{args.report} has n={candidate.get('n')}; promotion needs {FULL_TEST}")

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    client = MlflowClient()
    reference = champion_metrics(client)
    ref_name = f"{MODEL_NAME}@{ALIAS}"
    if reference is None:
        if args.reference_report is None:
            raise SystemExit("No champion yet: pass --reference-report (Colab 5-shot base eval)")
        reference = json.loads(args.reference_report.read_text())["metrics"]
        ref_name = str(args.reference_report.name)
    decision = decide(candidate, reference)
    print(f"Candidate {args.gguf_file} vs {ref_name}:")
    for k in ("json_valid", "product_macro_f1", "issue_macro_f1", "latency_median_s"):
        c, r = candidate.get(k), reference.get(k)
        print(f"  {k:18} {_fmt(c):>8}  ref {_fmt(r)}")
    print(("PROMOTE: " if decision.promote else "KEEP: ") + "; ".join(decision.reasons))
    if args.dry_run:
        return

    pointer = f"{args.gguf_repo}@{args.gguf_commit}/{args.gguf_file}"
    tags = {
        "gguf_repo": args.gguf_repo,
        "gguf_commit": args.gguf_commit,
        "gguf_file": args.gguf_file,
        "adapter_commit": args.adapter_commit,
        "dataset_revision": args.dataset_revision,
        "eval_report": args.report.name,
        "decision": "promote" if decision.promote else "keep",
        "decision_reasons": "; ".join(decision.reasons)[:5000],
        **{f"{METRIC_TAG}{k}": str(v) for k, v in candidate.items() if k != "n"},
    }
    mlflow.set_experiment("triage-finetune")
    with mlflow.start_run(run_name=f"promote-{args.gguf_file}") as run:
        mlflow.set_tags({"system": "promotion", "source": "local", "candidate": pointer})
        mlflow.log_metrics({k: v for k, v in candidate.items() if k != "n"})
        mlflow.log_dict({"pointer": pointer, "report": report["metrics"]}, "model_ref.json")
        source = f"{run.info.artifact_uri}/model_ref.json"
    try:
        client.create_registered_model(MODEL_NAME)
    except Exception as exc:
        if "already exists" not in str(exc).lower() and "RESOURCE_ALREADY_EXISTS" not in str(exc):
            raise
    version = client.create_model_version(MODEL_NAME, source, run_id=run.info.run_id, tags=tags)
    print(f"Registered {MODEL_NAME} v{version.version}")
    if decision.promote:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
        CHAMPION_TXT.parent.mkdir(parents=True, exist_ok=True)
        CHAMPION_TXT.write_text(pointer + "\n")
        print(f"Alias {ALIAS} -> v{version.version}; wrote {CHAMPION_TXT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
